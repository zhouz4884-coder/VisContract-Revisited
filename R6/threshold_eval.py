"""Confirm the cost of crossing the writer-only decision boundary on a disjoint bank."""
from pathlib import Path
import sys,json,time,torch
import tight
from tight import e,Model,Test,write,digest
import threshold_plan as th
@torch.inference_mode()
def evaluate(job,key):
    lock=json.loads(Path('threshold.json').read_bytes());pred=lock['calibrated'][key]
    origin=Path('Price'+('Fix' if key=='B'else '')+key)/'env.json'
    assert digest(origin)==pred['env']
    assert lock['script']==digest(th.__file__) and lock['protocol']==digest('预算分界.md')
    for f,h in lock['inputs'].items():assert digest(Path('../R5')/f)==h
    env=json.loads(origin.read_bytes())
    assert th.predict(env)==pred['plan']
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key)
    assert m.rule==env['prior']
    write(d/'env.json',dict(**m.env,script=digest(__file__),algorithm=digest(th.__file__),helper=digest(tight.__file__),
        driver=digest(tight.v.__file__),origin=pred['env'],argv=sys.argv,lock=digest('threshold.json')))
    e.SETS['first']=('../R5/doc_fresh96','doc');st=time.time()
    for j,r in enumerate(e.iterate('first',0,96)):
        assert not any(k['src']==r['source']for k in env['cal'])
        p=m.capture(r);p.check();assert p.suffix.size(1)<65
        rows,costs=th.schedule(pred['plan'],p.n,p.m)
        z,y=Test(p,rows).generate();seen={}
        for i,(name,arr)in enumerate(rows.items()):
            t=tuple(arr)
            if t in seen:
                other=seen[t];assert torch.equal(z[other],z[i])and y[other]==y[i]
            seen[t]=i
        if j==0:
            x,c=Test(p,rows).generate();assert torch.equal(z,x)and y==c
        native=m.native(m.prepare(r)[0]) if not j%12 else None
        write(d/f'i{j:04d}.json',dict(src=r['source'],qid=r['qid'],inputs=e.info(p),index=j,answers=dict(zip(rows,y)),
             rows=rows,bill=costs,native=native,duplicate=True))
        print(j+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert j==95;print('completed',96)
if __name__=='__main__':evaluate(*sys.argv[1:])