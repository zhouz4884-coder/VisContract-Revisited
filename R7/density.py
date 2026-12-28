"""Margin diagnostic. Same ranking and effective relative row supply to non-priority global sources."""
from pathlib import Path
import torch,sys,time,json
import engine4 as e,visual as v,density_plan as dp,position_plan as pp
@torch.inference_mode()
def run(job,key):
    d=Path(job);d.mkdir(exist_ok=False);m=e.Model(key)
    e.write(d/'env.json',dict(**v.environment(m),test=e.digest(__file__),supply=e.digest(dp.__file__),margin=e.digest('行数反证.md')))
    e.SETS['new']=('doc_new96','doc');st=time.time()
    for j,r in enumerate(e.iterate('new',0,96)):
        p,x,blank=v.capture(m,r['image'],r['source'],r['style'])
        ranks={'div':pp.maxmin(pp.unitgram(x.cpu().numpy()))}
        z=dp.schedules(m.rule,p.n);opts={n:('div',n,0)for n in z}
        ctrl=v.Mask(p,z,opts,ranks);q=v.bind(m,p,blank,r)
        a,b=ctrl.generate();assert torch.equal(a[2],a[-1])and b[2]==b[-1]
        if not j:
            aa,bb=ctrl.generate();assert torch.equal(a,aa)and b==bb
        e.write(d/f'i{j:04d}.json',dict(qid=r['qid'],index=j,src=p.src,inputs=e.info(p),rank=ranks['div'],rows=z,dup=True,
             answers=dict(zip(z,b)),native=m.native(q)if not j%12 else None))
        print(j+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',96)
if __name__=='__main__':run(*sys.argv[1:])