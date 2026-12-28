"""Evaluate locked priorities on previous R5 banks independent from the initial R6 images."""
import sys,json,time,torch
from pathlib import Path
import tight,transfer_plan as trp
from tight import e,Test,Model,write,digest
import threshold_plan as th
def overflow(z,N,m,rule):
    # Separate paired audit only for the high-budget diagnostic B baseline.
    rows={}
    for name in ['low','high']:
        src=z[name+'_prior'];rows[name+'_index']=src
        g=rule['sources']['global'];idx=[i for i in range(len(src)) if i not in g]
        assert all(src[i]==N for i in g)and len({rule['price'][i]for i in idx})==1
        a,b=divmod(sum(src[i] for i in idx),len(idx))
        alt=src.copy()
        for j,i in enumerate(idx):alt[i]=a+int(j<b)
        assert m<=min(alt) and max(alt)<=N and sum(src)==sum(alt)
        rows[name+'_balanced']=alt
    return rows
@torch.inference_mode()
def evaluate(job,key):
    lock=json.loads(Path('transfer_lock.json').read_bytes())
    assert lock['source']==digest(trp.__file__) and lock['protocol']==digest('迁移确认.md') and lock['solver']==digest('tight_plan.py')
    origin=Path('Price'+('Fix' if key=='B'else '')+key)/'env.json'
    assert digest(origin)==lock['env'][key]
    for f,h in lock['inputs'].items():assert digest(Path('../R5')/f)==h
    ref=json.loads(origin.read_bytes());measures=ref['policy']['measures']
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key)
    assert m.rule==ref['prior']
    write(d/'env.json',dict(**m.env,script=digest(__file__),algorithm=digest(trp.__file__),helper=digest(tight.__file__),
        driver=digest(tight.v.__file__),origin=digest(origin),argv=sys.argv,lock=digest('transfer_lock.json'),shared_helper=digest(th.__file__)))
    e.SETS['first']=('../R5/doc_fresh96','doc');st=time.time();j=0;memory={}
    for task,start in [('first',0),('pics',96)]:
        for r in e.iterate(task,start,start+96):
            assert not any(k['src']==r['source']for k in ref['cal'])
            p=m.capture(r);p.check();assert p.suffix.size(1)<65
            sample=p.n
            if sample not in memory:memory[sample]=trp.choices(m.rule,measures,p.n,p.m)
            assigned,fee=memory[sample];rows=dict(assigned)
            if key=='B' and task=='first':
                tail=th.schedule(json.loads(Path('threshold.json').read_bytes())['calibrated']['B']['plan'],p.n,p.m)[0]
                rows.update(overflow(tail,p.n,p.m,m.rule))
            z,y=Test(p,rows).generate();seen={}
            for i,(name,arr)in enumerate(rows.items()):
                a=tuple(arr)
                if a in seen:
                    q=seen[a];assert torch.equal(z[q],z[i])and y[q]==y[i]
                seen[a]=i
            if j%96==0:
                x,c=Test(p,rows).generate();assert torch.equal(z,x)and y==c
            native=m.native(m.prepare(r)[0])if not j%12 else None
            write(d/f'i{j:04d}.json',dict(src=r['source'],qid=r['qid'],inputs=e.info(p),index=r['ix'],task=task,answers=dict(zip(rows,y)),
                rows=rows,bill=fee,native=native,duplicate=True))
            j+=1;print(j,task,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert j==192;print('completed',j)
if __name__=='__main__':evaluate(*sys.argv[1:])