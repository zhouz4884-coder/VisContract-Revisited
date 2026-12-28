"""Out-of-task effect of frozen document precision plans; no answers or feedback from VisDial."""
from pathlib import Path
import torch,sys,json,time
import visual as v,engine4 as e,natural_prompt as pr,archive as arc,batch8 as batch,low8,natural_base as origin
from engine4 import Model,write,digest
@torch.inference_mode()
def run(name,tag):
    d=Path(name);d.mkdir(exist_ok=False);m=Model(tag)
    r,q=arc.price_env(tag)
    low=json.loads((Path('Low'+tag)/'env.json').read_bytes())['fit']['layouts']
    write(d/'env.json',dict(**m.env,argv=sys.argv,script=digest(__file__),train=digest('Dev'+tag+'/env.json'),
        low=digest('Low'+tag+'/env.json'),deps={p:digest(p)for p in ('natural64.zip','natural64.json','natural_prompt.py','natural_base.py','engine4.py','archive.py','quant.py','low8.py','batch8.py')}))
    t0=time.time()
    for j,sha,im,t in origin.cases():
        p,x,b=v.capture(m,im,sha,'chart');rank=torch.tensor(v.plan.maxmin(v.plan.unitgram(x.cpu().numpy())),device='cuda')
        z,_=v.plan.layouts(m.rule,r['policy']['measures'],p.n)
        lo,_=low8.schedules(m.rule,p.n,low,r)
        acts={'full':(p.blocks,batch.neutral(p))}
        for k in ('cal','last','flat'):acts[k]=batch.compressed(p,rank,z[k])
        acts['lowcal']=batch.compressed(p,rank,lo['cal'])
        memo={}
        for k in ('u33','credit','joint_rate','writer'):acts['q'+k]=batch.quantized(p,q[k],memo)
        for k in ('u22','fisher','separate','writer','joint_rate','content'):acts[k]=batch.quantized(p,low[k],memo)
        acts['dup']=acts['qcredit']
        handle=batch.from_mask(p,list(acts.values()))
        payload={}
        for kind in ('full','question_only'):
            f,ix,end=m.prepare(dict(source=sha,image=im,prompt=pr.prompt(t,kind),style='chart'))
            assert torch.equal(ix,p.idx) and torch.equal(f['input_ids'][:,:end],b['input_ids'][:,:end])
            ids=f['input_ids'][0,end:].tolist()
            a,y=handle.answer_rows([ids]*len(acts));k=list(acts).index('qcredit')
            assert torch.equal(a[k],a[-1])and y[k]==y[-1]
            payload[kind]=dict(zip(acts,y))
        write(d/f'i{j:04d}.json',dict(src=sha,index=j,qid=t['id'],N=p.n,answers=payload,repeat=True))
        print(j+1,round(time.time()-t0,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
        del handle,acts,memo,p,b
    assert j==63;print('completed',64)
if __name__=='__main__':run(*sys.argv[1:])