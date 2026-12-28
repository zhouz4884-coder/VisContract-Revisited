"""Within-layer interventions for residual local visual rows. A paired wrong image is diagnostic only."""
from pathlib import Path
import sys,time,math,json,os,numpy as np,torch
import engine2 as e
from engine2 import ORIG,Read,Model,write,digest,key_id
names=['full','absent','keep','uncorrected','alternative','donor','shift','mean','zero','duplicate']
class Inspect(Read):
    def __init__(self,p,other):
        super().__init__(p,[[] for k in names]);self.donor=other
        def select(u):
            assert p.m<=u.n
            ids=np.random.default_rng(key_id(u.src,1)).permutation(u.n)[:p.m]
            return u.idx[torch.tensor(ids,device='cuda')].sort().values
        self.alt=select(p);self.dd=select(other)
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i);p=self.p;B,_,T,_=q.shape;local=p.model.kinds[i]=='sliding_attention'
        assert k.size(2)==self.history+T
        def expand(y,side):
            x=p.blocks[i][side]
            z=torch.cat([x.expand(B,-1,-1,-1),y],2)
            if local:
                src=self.donor.blocks[i][side]
                z[4].index_copy_(1,p.keep,x[0].index_select(1,self.alt))
                z[5].index_copy_(1,p.keep,src[0].index_select(1,self.dd))
                if side:
                    a=x[0].index_select(1,p.keep)
                    z[6].index_copy_(1,p.keep,a.roll(1,1))
                    z[7].index_copy_(1,p.keep,a.float().mean(1,keepdim=True).to(x.dtype).expand_as(a))
                    z[8].index_fill_(1,p.keep,0.)
            return z
        K=expand(k,0);V=expand(v,1)
        if i==0:
            base=torch.zeros(B,1,T,K.size(2),dtype=q.dtype,device='cuda')
            if T>1:base[:,:,:,-T:]=torch.full((T,T),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)
            test=base.clone()
            test[1,:,:,p.idx]=-torch.inf
            test[2:,:,:,p.lose]=-torch.inf
            test[2:,:,:,p.keep]=math.log(p.n/p.m)
            test[3,:,:,p.keep]=0.
            self.m=(base,test)
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,self.m[int(local)],is_causal=False,**kw)
@torch.inference_mode()
def main():
    job,key=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    m=Model(key);write(d/'env.json',dict(**m.env,argv=sys.argv,script=digest(__file__),names=names))
    t0=time.time();j=0
    for label in ('doc','chart'):
        for a,b in zip(e.iterate(label,0,48),e.iterate(label,48,96)):
            u=m.capture(a);v=m.capture(b);u.check();v.check()
            for r,p,donor in ((a,u,v),(b,v,u)):
                z,y=Inspect(p,donor).generate()
                assert p.src!=donor.src and torch.equal(z[2],z[-1])and y[2]==y[-1]
                if r['ix']==0:
                    z0,y0=Inspect(p,donor).generate();assert y0==y and torch.equal(z0,z)
                record=dict(qid=r['qid'],src=r['source'],set=label,ix=r['ix'],pair=r['ix']%48,donor=donor.src,N=p.n,m=p.m,
                            first=dict(zip(names,e.kl(z).tolist())),out=dict(zip(names,y)),dup=True)
                write(d/f'i{j:04d}.json',record);j+=1
            del u,v,p,donor
            print(j,label,round(time.time()-t0,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',j)
if __name__=='__main__':main()