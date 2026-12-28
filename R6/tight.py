"""Additional common-vs-independent-support BF16 test. Only physical owners receive row allocations."""
import sys,json,time,math
from pathlib import Path
import torch,numpy as np
import engine4 as e
sys.modules['engine']=e
import valuation as v,tight_plan as opt
from engine4 import Model,Read,write,digest,key_id
class Test(v.Eval):
    def __init__(self,p,rows):
        order=list(rows)
        Read.__init__(self,p,[[]for _ in order])
        self.names=order;self.rows=rows;self.bias=[]
        common=np.random.default_rng(key_id(p.src,0)).permutation(p.n)
        for i in range(len(p.model.rule['price'])):
            ind=np.random.default_rng(key_id(p.src,i+11)).permutation(p.n)
            b=np.zeros((len(order),p.n),dtype=np.float32)
            for j,name in enumerate(order):
                n=rows[name][i]
                assert p.m<=n<=p.n
                if n==p.n:continue
                seq=common if name.startswith('common_') else ind
                b[j].fill(-np.inf);b[j,seq[:n]]=math.log(p.n/n)
            assert np.isfinite(b).sum(1).tolist()==[r[i]for r in rows.values()]
            self.bias.append(torch.tensor(b,device='cuda',dtype=e.DT))
@torch.inference_mode()
def main(job,tag):
    d=Path(job);d.mkdir(exist_ok=False);m=Model(tag)
    prior=Path('Price'+('Fix'if tag=='B'else '')+tag)/'env.json'
    ref=json.loads(prior.read_bytes());assert ref['prior']==m.rule
    cal=ref['policy']['measures'];done={}
    write(d/'env.json',dict(**m.env,script=digest(__file__),algorithm=digest(opt.__file__),helper=digest(v.__file__),
       origin=digest(prior),protocol=digest('紧预算.md'),argv=sys.argv))
    j=0;st=time.time()
    for which in ['doc','chart']:
        for r in e.iterate(which,0,96):
            p=m.capture(r);p.check();key=p.n,p.m
            if key not in done:done[key]=opt.schedule(m.rule,cal,*key)
            rows,bill=done[key];names=list(rows)
            z,y=Test(p,rows).generate()
            a,b=names.index('repeat'),names.index('tight_struct')
            assert torch.equal(z[a],z[b])and y[a]==y[b]
            if r['ix']==0:
                z2,y2=Test(p,rows).generate()
                assert torch.equal(z,z2)and y==y2
            write(d/f'i{j:04d}.json',dict(inputs=e.info(p),set=which,qid=r['qid'],src=r['source'],index=r['ix'],rows=rows,
                bill=bill,answers=dict(zip(names,y)),duplicate=True))
            j+=1
            print(j,which,round(time.time()-st,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j)
if __name__=='__main__':main(*sys.argv[1:])