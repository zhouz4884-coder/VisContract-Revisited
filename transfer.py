"""Frozen ratio transfer to Qwen3-VL-4B, pure diagnostic. Qwen3 has 36 layers and eight KV heads.
Build accepts image only; read accepts only the compressed binary files and question JSON.
All masks keyed by absolute positions before prefill. Dynamic retrieval uses that arm's own pivot."""
import sys,time,math,json,hashlib,io,struct,zipfile
from pathlib import Path
import torch
import thinstore as t,bank as b,v2_probe as a
from transformers import Qwen3VLForConditionalGeneration,AutoTokenizer,AutoProcessor
from bank import write,sha,DT,D
mp=D/'VLAtest/baseline_matrix_v3/data/models/Qwen3-VL-4B-Instruct/ebb281ec70b05090aa6165b016eac8ec08e71b17'
def setup():
    model=Qwen3VLForConditionalGeneration.from_pretrained(str(mp),dtype=DT,attn_implementation='sdpa',use_safetensors=True,device_map={'':'cuda:0'},local_files_only=True).eval()
    assert len(model.model.language_model.layers)==36
    return model
def save(raw,net,proc,path):
    im=b.Image.open(io.BytesIO(raw)).convert('RGB')
    text=proc.apply_chat_template([dict(role='user',content=[dict(type='image',image=im)])],tokenize=False,add_generation_prompt=True)
    text=text.split('<|vision_end|>')[0]+'<|vision_end|>'
    x=proc(text=[text],images=[im],return_tensors='pt')
    f={k:(v.to('cuda',DT) if v.is_floating_point() else v.cuda()) for k,v in x.items() if k!='token_type_ids'}
    pos=net.model.get_rope_index(input_ids=f['input_ids'],image_grid_thw=f['image_grid_thw'],attention_mask=f['attention_mask'])[0]
    z=torch.where(f['input_ids'][0]==net.config.image_token_id)[0];s=int(z[0]);e=int(z[-1])+1;n=e-s
    assert e+1==f['input_ids'].shape[1] and len(z)==n
    p=net.model(input_ids=f['input_ids'],pixel_values=f['pixel_values'],image_grid_thw=f['image_grid_thw'],position_ids=pos,use_cache=True)
    cache=[p.past_key_values[i] for i in range(36)]
    assert cache[0][0].shape[1:]==(8,e+1,128)
    feature,ok,_=a.feats(cache,s,e,torch.float32)
    order=a.block(feature,ok,[math.ceil(n*(1-.85)),math.ceil(n*.25)])
    with path.open('xb') as g:
        g.write(struct.pack('<8i',733000,1,n,s,int(pos[0,0,-1])+1,2,64,len(order)))
        for k in [0,1]:
            zs=[];ms=[];ts=[]
            for j,h in enumerate(cache):
                u=h[k][0];x=u[:,s:e]
                q,m,check=b.codec(x,2,64,k==0)
                if j==0:b.check_one(q,m,check,2,64,k==0,x)
                zs.append(q);ms.append(m);ts.append(torch.cat([u[:,:s],u[:,e:]],dim=1))
            for arr in (zs,ms,ts):g.write(torch.stack(arr).contiguous().cpu().view(torch.uint8).numpy().tobytes())
        g.write(order.short().cpu().numpy().tobytes())
class Page(t.Page):
    def __init__(self,path):
        raw=bytearray(path.read_bytes())
        sig,rev,n,s,start,bit,g,count=struct.unpack('<8i',raw[:32]);assert sig==733000 and bit==2 and g==64
        self.n=n;self.b=bit;self.g=g;self.B=count;self.s=s;self.pos=start
        self.buf=torch.frombuffer(raw,dtype=torch.uint8).to('cuda');self.length=len(raw)
        offset=32
        def view(shape,dtype):
            nonlocal offset
            end=offset+math.prod(shape)*dtype.itemsize
            r=self.buf[offset:end].view(dtype).reshape(shape);offset=end;return r
        self.kz=view((36,8,n,32),torch.uint8);self.km=view((36,8,math.ceil(n/64),128,2),torch.float16);self.kt=view((36,8,s+1,128),DT)
        self.vz=view((36,8,n,32),torch.uint8);self.vm=view((36,8,n,2,2),torch.float16);self.vt=view((36,8,s+1,128),DT)
        self.order=view((count,),torch.int16)
        assert offset==self.length
class Control(t.Paths):
    def __init__(self,p,arms):
        self.p=p;self.batch=len(arms);self.pre=True;self.ids={};self.masks={}
        self.parent=p.order.long().sort().values;self.positions=torch.arange(p.n,device='cuda')
        self.record={};self.choices=[];self.groups={};self.account=[0]*len(arms)
        pivot=18 # 19/36 open by this point vs 15/28.
        routing=('early','m1','short','long','cold')
        self.plans=[(pivot,'all','new' if a in routing else 'none',p.B) for a in arms]
        for i in range(36):
            modes=[]
            for j,k in enumerate(arms):
                mode='all'
                if k in ('thin','m1','short','long','fixed') and i<9:mode='static'
                if k=='static' or (k=='cold' and i<=pivot):mode='static'
                if k=='fixed' and i>pivot:mode='static'
                if k in routing and i>pivot:mode='new'
                if (k=='short' and i>=24) or (k=='long' and i>=30):mode='static'
                if (k=='10' and i>=31) or (k=='01' and 26<=i<31) or (k=='00' and i>=26):mode='none'
                size={'all':p.n,'static':p.B,'new':p.B,'none':0}[mode]
                modes.append((mode,size));self.account[j]+=size
            self.groups[i]=modes
@torch.inference_mode()
def main():
    job,stage,archive,qs,style=sys.argv[1:6];d=Path(job);d.mkdir(exist_ok=False)
    b.MP=mp
    write(d/'env.json',dict(**b.env(),script=b.sha(__file__),argv=sys.argv,engine=b.sha(t.__file__)))
    st=time.time();net=setup()
    if stage=='write':
        proc=AutoProcessor.from_pretrained(str(mp),local_files_only=True,max_pixels=3072*32*32)
        num=0
        for source in archive.split(','):
            with zipfile.ZipFile(source) as ar:
                items=json.loads(ar.read('index.json'))
                for r in items:
                    raw=ar.read(r['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==r['sha']
                    path=d/f'{num:03d}.bin';save(raw,net,proc,path)
                    write(d/f'{num:03d}.json',dict(key=r['id'],image_sha=r['sha'],sha=sha(path)))
                    num+=1;print(num,round(time.time()-st,1))
        print('completed',num);return
    del net.model.visual
    tk=AutoTokenizer.from_pretrained(str(mp),local_files_only=True)
    arms=['full','static','thin','fixed','m1','cold','early','short','long','10','01','00','duplicate']
    j=0
    for qfile in qs.split(','):
        for item in t.questions(qfile):
            path=Path(archive)/f'{j:03d}.bin'
            assert json.loads(path.with_suffix('.json').read_text())['key']==item['id']
            p=Page(path);rows=[]
            for u in item['qs']:
                tokens=t.suffix(tk,u['q'],style)
                ctl=Control(p,arms);a,y=t.forward(net,tk,p,tokens,arms,ctl,24)
                assert a['full']==a['duplicate'] and torch.equal(y[0],y[-1])
                if j==0:
                    a2,y2=t.forward(net,tk,p,tokens,arms,Control(p,arms),24)
                    assert a==a2 and torch.equal(y,y2)
                rows.append(dict(key=u['id'],output=a,reads=dict(zip(arms,ctl.account))))
            write(d/f'i{j:04d}.json',dict(id=item['id'],N=p.n,B=p.B,logical_layers=36,bytes=p.length,sha=sha(path),rows=rows))
            j+=1;print(j,round(time.time()-st,1))
    print('completed',j)
if __name__=='__main__':main()
