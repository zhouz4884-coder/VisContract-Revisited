"""Reader versus writer credit under an identical symmetric rate model."""
import torch,sys,math,json,time
from pathlib import Path
import engine4 as e,visual as v,dialog_io as dc,batch8 as bt,reuse_plan
from engine4 import digest,write,Model
@torch.inference_mode()
def run(job,tag):
    d=Path(job);d.mkdir(exist_ok=False);m=Model(tag)
    ref=json.loads(v.origin(tag).read_bytes())
    plans=reuse_plan.allocation(ref)
    low=json.loads(Path('Low'+tag+'/env.json').read_bytes())
    assert low['fit']['layouts']['joint_rate']==plans['joint']
    plans['fisher']=low['fit']['layouts']['fisher']
    plans['norm']=reuse_plan.normalized(m.rule,low['fit']['cal'])
    write(d/'env.json',dict(**m.env,script=digest(__file__),planner=digest('reuse_plan.py'),argv=sys.argv,
             low=digest('Low'+tag+'/env.json'),origin=digest(v.origin(tag)),plans=plans,protocol=digest('迁移反证.md')))
    st=time.time()
    for j,sha,im,qs in dc.cases('reserve96'):
        p,emb,blank=v.capture(m,im,sha,'doc')
        memo={};arms={k:bt.quantized(p,z,memo)for k,z in plans.items()};arms['dup']=arms['joint']
        ctrl=bt.from_mask(p,list(arms.values()))
        q1,q2=[q['q']for q in qs]
        f,end=dc.native(m,im,q1);assert torch.equal(f['input_ids'][:,:end],blank['input_ids'][:,:end])
        first=f['input_ids'][0,end:].tolist();sep=dc.bridge(m,first,q1)
        z,a=ctrl.answer_rows([first]*len(arms))
        suffix=[dc.suffix(m,sep,q1,y['text'],q2)for y in a]
        z2,b=ctrl.answer_rows(suffix)
        assert torch.equal(z[0],z[-1])and torch.equal(z2[0],z2[-1])and a[0]==a[-1]and b[0]==b[-1]
        out=dict(zip(arms,[dict(first=u,own=w)for u,w in zip(a,b)]))
        for k,h in plans.items():
            for l,t in plans.items():
                if h==t:assert out[k]==out[l]
        write(d/f'i{j:04d}.json',dict(index=j,src=sha,qids=[q['id']for q in qs],N=p.n,s=p.end-p.n,answers=out))
        del ctrl,p,arms,memo,blank,f
        print(j+1,round(time.time()-st,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',96)
if __name__=='__main__':run(*sys.argv[1:])