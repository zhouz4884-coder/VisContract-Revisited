"""Transfer the same terminal-source rule to hybrid models without shared KV."""
import sys,json,time,torch,math,numpy as np
from pathlib import Path
import tight,tight_plan as tp
from tight import Test,e,Model,digest,write
def choices(v,scores,N,m):
    g=v['sources']['global'];p=v['price']
    assert not v['shared']and len(set(p))==1 and v['owner']==list(range(v['n']))
    n=len(p);step=(N-m)//2
    amt=len(g)*step;budget=amt+m*n
    out={}
    for k in ('equal','last','previous','back'):
        z=[m]*n;u=amt;order=g[::-1]
        if k=='previous':order[:2]=order[1::-1]
        for j,i in enumerate(order):
            fill=(k=='back' or (k!='equal'and j==0))
            take=min(N-m,u)if fill else math.ceil(u/(len(order)-j))
            z[i]+=take;u-=take
        assert u==0;out[k]=z
    out['joint']=tp.solve(scores['joint'],[1]*n,m,N,budget)
    out['uniform']=tp.solve([1]*n,[1]*n,m,N,budget)
    assert all(sum(z)==budget and min(z)>=m and max(z)<=N for z in out.values())
    out['full']=[N]*n;out['repeat']=out['last']
    return out,budget*p[0]
@torch.inference_mode()
def run(job,key):
    lock=json.loads(Path('transfer_lock.json').read_bytes())
    for f,h in lock['inputs'].items():assert digest(Path('../R5')/f)==h
    source=Path('Price'+key)/'env.json';ref=json.loads(source.read_bytes())
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key);assert ref['prior']==m.rule
    write(d/'env.json',dict(**m.env,script=digest(__file__),algorithm=digest(tp.__file__),helper=digest(tight.__file__),
           driver=digest(tight.v.__file__),origin=digest(source),argv=sys.argv,protocol=digest('末位反证.md'),lock=digest('transfer_lock.json')))
    e.SETS['first']=('../R5/doc_fresh96','doc');st=time.time();memory={}
    for j,r in enumerate(e.iterate('first',0,96)):
        p=m.capture(r);p.check();assert not any(x['src']==r['source']for x in ref['cal'])
        if p.n not in memory:memory[p.n]=choices(m.rule,ref['policy']['measures'],p.n,p.m)
        rows,fee=memory[p.n];z,y=Test(p,rows).generate()
        assert torch.equal(z[1],z[-1])and y[1]==y[-1]
        if j==0:
            x,c=Test(p,rows).generate();assert torch.equal(z,x)and y==c
        native=m.native(m.prepare(r)[0])if not j%12 else None
        write(d/f'i{j:04d}.json',dict(src=r['source'],qid=r['qid'],inputs=e.info(p),index=j,answers=dict(zip(rows,y)),
            rows=rows,bill=fee,native=native,duplicate=True))
        print(j+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert j==95;print('completed',96)
if __name__=='__main__':run(*sys.argv[1:])