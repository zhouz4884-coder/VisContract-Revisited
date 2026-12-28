"""Inference accepts just an already serialized binary page and text. No image path or vision tower."""
from pathlib import Path
import sys,time,math,os,json,hashlib,struct
import torch, torch.nn.functional as F
from transformers import AutoTokenizer,Qwen2_5_VLForConditionalGeneration, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from bank import MP,DT,env,sha,expand,nbytes,write
ORIG=ALL_ATTENTION_FUNCTIONS['sdpa']
def init():
    torch.manual_seed(20261227)
    tk=AutoTokenizer.from_pretrained(str(MP),local_files_only=True)
    net=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(MP),use_safetensors=True,dtype=DT,local_files_only=True,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    del net.model.visual
    torch.cuda.empty_cache()
    assert net.config.num_hidden_layers==28
    return tk,net
class Page:
    def __init__(self,p):
        raw=bytearray(Path(p).read_bytes())
        magic,v,N,S,pos,b,g,c=struct.unpack('<8i',raw[:32])
        assert (magic,v)==(871223,1) and b in (1,2,4) and N>0
        self.n=N;self.s=S;self.pos=pos;self.b=b;self.g=g;self.length=len(raw)
        self.buf=torch.frombuffer(raw,dtype=torch.uint8).to('cuda')
        off=32
        def view(size,dtype):
            nonlocal off
            end=off+math.prod(size)*dtype.itemsize
            val=self.buf[off:end].view(dtype).reshape(size)
            off=end
            return val
        self.kz=view((28,4,N,128*b//8),torch.uint8)
        self.km=view((28,4,(N+g-1)//g,128,2),torch.float16)
        self.kt=view((28,4,S+1,128),DT)
        self.vz=view((28,4,N,128*b//8),torch.uint8)
        self.vm=view((28,4,N,128//g,2),torch.float16)
        self.vt=view((28,4,S+1,128),DT)
        self.order=view((c,),torch.int16)
        assert off==len(raw)==self.buf.untyped_storage().nbytes()
        self.B=c
    def get(self,i,ids=None):
        return (expand(self.kz[i],self.km[i],self.b,self.g,True,ids),expand(self.vz[i],self.vm[i],self.b,self.g,False,ids))
def times():
    torch.cuda.synchronize();return time.perf_counter()
def suffix(tk,q,style='doc'):
    extra='\nAnswer with the shortest answer supported by the document. Output only the answer.' if style=='doc' else '\nAnswer the question using a single word or phrase.'
    text=tk.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=q+extra)])],tokenize=False,add_generation_prompt=True)
    assert text.count('<|vision_end|>')==1
    txt=text.split('<|vision_end|>')[1]
    return torch.tensor(tk.encode(txt,add_special_tokens=False),device='cuda')[None]
def score(q,k,w,scale):
    # k: [H,N,D] already rotary. w: [H,T,D], all other keys incl. current question.
    h,n,d=k.shape;L=q.shape[1]
    keys=torch.cat([k,w],1)
    s=(q.float().reshape(h,-1,L,d)@keys.float()[:,None].transpose(-1,-2))*scale
    s[...,-L:]+=torch.full((L,L),-torch.inf,dtype=torch.float32,device='cuda').triu_(1)
    z=s.softmax(-1)[...,:n].mean((0,1,2))
    return F.avg_pool1d(z[None,None],5,1,2,count_include_pad=False).flatten()
def choose(scores,B):
    return torch.topk(scores,B,sorted=False).indices.sort().values
def mk_mask(batch,w,n,pad):
    # valid left visual extent pad[h]; question+decode text at end
    x=torch.zeros((batch,1,w,n),dtype=DT,device='cuda')
    if w>1:x[:,:,:,-w:]=torch.full((w,w),-torch.inf,device='cuda',dtype=DT).triu_(1)
    for j,a,b in pad:x[j,:,:,a:b]=-torch.inf
    return x
class Paths:
    """Batched diagnostic. Each layer executes once. Only current layer temporary materialization."""
    def __init__(self,page,plans):
        self.p=page;self.plans=plans;self.ids={};self.masks={};self.pre=True
        self.parent=page.order.long().sort().values
        self.positions=torch.arange(page.n,device='cuda')
        self.batch=len(plans)
        self.record={};self.choices=[]
        self.groups={}
        self.account=[0]*self.batch
        for l in range(28):
            tags=[]
            for j,(pivot,prior,post,count) in enumerate(plans):
                mode=prior if l<=pivot else post
                size=page.n if mode=='all' else 0 if mode=='none' else page.B if mode=='static' else count
                self.account[j]+=size
                tags.append((mode,size))
            self.groups[l]=tags
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;p=self.p;w=q.shape[-2];S=p.s+1
        # No full-precision visual past is written into the model's DynamicCache.
        A,B=p.get(i)
        txt_k=torch.cat([p.kt[i][None].expand(self.batch,-1,-1,-1),k],2)
        txt_v=torch.cat([p.vt[i][None].expand(self.batch,-1,-1,-1),v],2)
        if self.pre:
            for j,(pivot,prior,post,c) in enumerate(self.plans):
                if i==pivot and post=='new':
                    z=score(q[j],A,txt_k[j],kw['scaling'])
                    self.ids[j]=choose(z,c)
                    self.record[j]=z
        tags=self.groups[i];n=max(y for _,y in tags)
        if self.pre:
            ids=[];pad=[]
            for j,(mode,size) in enumerate(tags):
                ind=self.positions if mode=='all' else self.parent if mode=='static' else self.positions[:0] if mode=='none' else self.ids[j]
                assert ind.numel()==size
                if size<n:
                    ind=F.pad(ind,(0,n-size));pad.append((j,size,n))
                ids.append(ind)
            self.choices.append((torch.stack(ids),pad))
        idx,pad=self.choices[i]
        K=torch.cat([A.transpose(0,1)[idx].transpose(1,2),txt_k],2)
        V=torch.cat([B.transpose(0,1)[idx].transpose(1,2),txt_v],2)
        # text prefix follows visual keys in storage only; rotary positions unchanged.
        tag=(w,K.shape[2],tuple(pad))
        if tag not in self.masks:self.masks[tag]=mk_mask(self.batch,w,K.shape[2],pad)
        return ORIG(mod,q,K,V,self.masks[tag],**kw)
def plan(name,p):
    # one complete pass per question. Last full layer is zero-based; no oracle scoring.
    N=p.n;B=p.B
    if name in ('full','duplicate'):return (27,'all','all',N)
    if name in ('static','static2'):return (27,'static','static',B)
    if name=='blank':return (27,'none','none',0)
    key,index=name.split('_',1);l=int(index)
    return (l,'static' if key=='cold' else 'all',
            {'r':'new','weak':'static','drop':'none','cold':'new','tight':'new','tiny':'new'}[key],
            B//2 if key=='tight' else B//4 if key=='tiny' else B)
def forward(net,tk,page,inp,arms,controller,cap=24):
    c=DynamicCache();bs=len(arms);x=inp.expand(bs,-1)
    eos=torch.tensor(net.generation_config.eos_token_id,device='cuda').flatten()
    pos=torch.arange(page.pos,page.pos+x.shape[-1],device='cuda').view(1,1,-1).expand(3,bs,-1)
    r=[];stopped=torch.zeros(bs,dtype=torch.bool,device='cuda')
    ALL_ATTENTION_FUNCTIONS['sdpa']=controller
    try:
        for j in range(cap):
            controller.pre=j==0
            z=net.model.language_model(input_ids=x,position_ids=pos,past_key_values=c,use_cache=True,return_dict=True)
            logits=net.lm_head(z.last_hidden_state[:,-1,:]).float()
            if j==0:
                first=logits
                assert c.get_seq_length()==inp.shape[-1]
            x=logits.argmax(-1,keepdim=True);r.append(x[:,0])
            stopped|=(x==eos[None,:]).any(-1)
            if bool(stopped.all()):break
            pos=pos[:,:,-1:]+1
    finally:ALL_ATTENTION_FUNCTIONS['sdpa']=ORIG
    assert torch.isfinite(first).all()
    ans={};stop=set(eos.tolist())
    for arm,seq in zip(arms,torch.stack(r,1).tolist()):
        n=next((j for j,t in enumerate(seq) if t in stop),len(seq))
        ans[arm]=dict(ids=seq[:n],text=tk.decode(seq[:n],skip_special_tokens=True).strip(),eos=n<len(seq))
    return ans,first
def batch(net,tk,page,inp,arms,cap):
    ctl=Paths(page,[plan(n,page) for n in arms])
    a,f=forward(net,tk,page,inp,arms,ctl,cap)
    if 'duplicate' in arms:
        assert torch.equal(f[arms.index('full')],f[arms.index('duplicate')]) and a['full']==a['duplicate']
    return a,{n:ctl.account[i] for i,n in enumerate(arms)}
def init_run(s):
    d=Path(s);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**env(),engine=sha(__file__),argv=sys.argv))
    return d
def questions(qf):
    return json.loads(Path(qf).read_bytes())
@torch.inference_mode()
def trial():
    out,src,tag,qs,arm,style=sys.argv[1:7]
    t=time.time();d=init_run(out);tk,net=init();print('loaded',time.time()-t,flush=True)
    rows=questions(qs);arms=arm.split(',')
    for ix,row in enumerate(rows):
        path=Path(src)/(str(row['index']).zfill(3)+'_'+tag+'.bin')
        page=Page(path);answers=[]
        for idx,it in enumerate(row['qs']):
            toks=suffix(tk,it['q'],style)
            torch.cuda.reset_peak_memory_stats();m0=torch.cuda.memory_allocated()
            a,counts=batch(net,tk,page,toks,arms,24)
            delta=torch.cuda.max_memory_allocated()-m0
            if ix==0 and idx==0:
                rep,_=batch(net,tk,page,toks,arms,24);assert a==rep
            answers.append(dict(key=it['id'],tokens=toks[0].tolist(),output=a,peak_extra=delta,reads=counts))
        v=dict(id=row['id'],index=row['index'],sha=sha(path),N=page.n,B=page.B,bytes=page.length,rows=answers)
        write(d/f'i{ix:04d}.json',v);del page
        print(ix+1,round(time.time()-t,1),flush=True)
    print('completed',len(rows),flush=True)
if __name__=='__main__':trial()
