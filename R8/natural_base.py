"""VisDial validation: natural follow-up, controlled history, no-image reference, no labels."""
from pathlib import Path
import torch,sys,json,zipfile,hashlib,io,time
from PIL import Image
import visual as v,engine4 as e,natural_prompt as nprompt
from engine4 import Model,Read,write,digest,info
def cases():
    with zipfile.ZipFile('natural64.zip')as z:
        meta=json.loads(z.read('index.json'))
        for r in nprompt.readrows():
            im=meta[r['index']];q=r['qs'][0]
            blob=z.read(str(r['id'])+'.jpg')
            assert hashlib.sha256(blob).hexdigest()==im['sha']==r['sha']
            yield r['index'],r['sha'],Image.open(io.BytesIO(blob)).convert('RGB'),q
def blind(m,text):
    chat=[dict(role='user',content=[dict(type='text',text=text+'\nAnswer the question using a single word or phrase.')])]
    prompt=m.proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
    f=m.tt(prompt,add_special_tokens=False,return_tensors='pt')
    ids=f['input_ids'].cuda()
    assert not (ids==m.marker).any()
    return m.native(dict(input_ids=ids,attention_mask=torch.ones_like(ids)))
@torch.inference_mode()
def start(name,tag):
    d=Path(name);d.mkdir(exist_ok=False);m=Model(tag)
    ref=json.loads(v.origin(tag).read_bytes())
    write(d/'env.json',dict(**m.env,argv=sys.argv,origin=digest(v.origin(tag)),script=digest(__file__),
         inputs={u:digest(u)for u in ('natural64.zip','natural64.json','intro.md','natural_prompt.py','visual.py','position_plan.py','tight_plan.py')}))
    st=time.time()
    for j,sha,im,q in cases():
        p,x,blank=v.capture(m,im,sha,'chart')
        mask=v.orders(p,x,False);z,op=v.policies(m.rule,ref['policy']['measures'],p.n,p.m)
        opts={k:op[k]for k in ('full','div_flat','div_equal','div_last','div_prev','div_cal','div_back','duplicate')}
        ctl=v.Mask(p,z,opts,mask)
        results={};check=None;sizes={}
        for kind in ('full','question_only'):
            text=nprompt.prompt(q,kind)
            r=dict(source=sha,image=im,qid=q['id'],prompt=text,style='chart',tag='natural',ix=j)
            f,idx,end=m.prepare(r);assert p.end==end and torch.equal(p.idx,idx)and torch.equal(blank['input_ids'][:,:end],f['input_ids'][:,:end])
            for u in ('pixel_values','image_position_ids'):
                if u in f:assert torch.equal(blank[u],f[u])
            p.suffix=f['input_ids'][:,end:];p.length=f['input_ids'].size(1)
            raw,y=ctl.generate();assert torch.equal(raw[3],raw[-1])and y[3]==y[-1]
            if not j:
                check2,y2=ctl.generate();assert torch.equal(check2,raw)and y2==y
            results[kind]=dict(zip(opts,y));sizes[kind]=info(p)
            if kind=='full' and not j%8:check=m.native(f)
        results['blind']=blind(m,nprompt.prompt(q,'blind'))
        write(d/f'i{j:04d}.json',dict(index=j,src=sha,qid=q['id'],inputs=sizes,rows=z,output=results,native=check,dup=True))
        print(j+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert j==63;print('completed',64)
if __name__=='__main__':start(*sys.argv[1:])