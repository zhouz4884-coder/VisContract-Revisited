"""Contrast shared support with marginally balanced alternatives and a same-union control."""
from pathlib import Path
import sys,os,time,math,torch,numpy as np
import engine2 as e
sys.modules['engine']=e
from engine import Read,Model,write,digest,ORIG
import run
def units(m):
    owners=m.rule['owner'];L=m.L
    shared=m.rule['shared'];assert shared
    g=[i for i,j in enumerate(owners)if j==L-shared-1]
    a=[i for i,j in enumerate(owners)if j==L-shared-2]
    matched=[i-1 for i in g];assert set(matched)<=set(a)
    return {'G':g,'peer':matched,'A':a}
def pairs(units):
    arms={'full':{}}
    for label,nodes in units.items():
        if label=='A':
            arms['Aaa']={i:1 for i in nodes};continue
        for name,l,r in [('aa',1,1),('bb',2,2),('ab',1,2),('ba',2,1),('union',3,3)]:
            arms[label+name]={i:(l if j%2==0 else r)for j,i in enumerate(nodes)}
    arms['repeat']=arms['Gaa']
    return arms
class Mixed(Read):
    def __init__(self,p,plans):
        super().__init__(p,[[]for _ in plans])
        self.orders=torch.tensor([[pattern.get(i,0)for pattern in plans.values()]for i in range(p.model.L)],device='cuda')
        self.patterns=plans
        perm=torch.tensor(np.random.default_rng(e.key_id(p.src,0)).permutation(p.n),device='cuda')
        order=p.idx[perm];n=p.n;m=p.m
        assert torch.equal(p.keep,order[:m].sort().values)and 2*m<=n
        self.local=torch.full((4,n),-torch.inf,device='cuda',dtype=e.DT)
        self.local[0]=0;self.local[1,perm[:m]]=math.log(n/m);self.local[2,perm[m:2*m]]=math.log(n/m)
        self.local[3,perm[:2*m]]=math.log(n/(2*m))
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i);p=self.p;B,H,n,D=q.shape
        pk,pv=p.blocks[i]
        assert k.size(2)==self.history+n
        K=torch.cat([pk.expand(B,-1,-1,-1),k],2);V=torch.cat([pv.expand(B,-1,-1,-1),v],2)
        mask=torch.zeros((B,1,n,K.size(2)),device=q.device,dtype=q.dtype)
        if n>1:mask[:,:,:,-n:]=torch.full((n,n),-torch.inf,device=q.device,dtype=q.dtype).triu_(1)
        mask[:,:,:,p.idx]=self.local.index_select(0,self.orders[i])[:,None,None,:]
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,mask,is_causal=False,**kw)
def one(model,r,groups,arms):
    p=model.capture(r);p.check()
    score,y=Mixed(p,arms).generate()
    ans=dict(zip(arms,y))
    assert torch.equal(score[1],score[-1])and ans['Gaa']==ans['repeat']
    if r['ix']==0:
        ref,aa=Mixed(p,arms).generate()
        assert torch.equal(score,ref)and aa==y
    hist=run.history(ans['full'],model);src=torch.cat([p.suffix,p.suffix.new_tensor([hist[:-1]])],1)
    T=len(hist);z=Mixed(p,arms).forward(src,last=T)[0]
    assert torch.equal(z[1],z[-1])
    base=z[0].clone();prob=base.log_softmax(-1)
    def loss(q):
        return (prob.exp()*(prob-q.log_softmax(-1))).sum(-1).clamp_min(0)
    kl=dict(zip(arms,e.kl(z).tolist()))
    delta={lab:torch.zeros_like(base)for lab in groups}
    single={};bank=sorted(set(groups['G']+groups['A']))
    for l in range(0,len(bank),len(arms)-3):
        current=bank[l:l+len(arms)-3]
        plan=[[],groups['G']]+[[k]for k in current]+[[]]*(len(arms)-len(current)-2)
        values=Read(p,plan).forward(src,last=T)[0]
        assert torch.equal(values[0],base) and torch.equal(values[1],z[1])
        for index,pred in zip(current,values[2:]):
            single[index]=loss(pred).tolist()
            for lab,nodes in groups.items():
                if index in nodes:delta[lab]+=pred-base
    additive={lab:loss(base+diff).tolist() for lab,diff in delta.items()}
    return dict(qid=r['qid'],src=r['source'],set=r['tag'],ix=r['ix'],N=p.n,m=p.m,kl=kl,single=single,
          additive=additive,answers=ans,control=True)
@torch.inference_mode()
def main():
    job,key=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    m=Model(key);st=time.time();groups=units(m);arms=pairs(groups)
    write(d/'env.json',dict(**m.env,argv=sys.argv,script=digest(__file__),helper=digest(run.__file__),groups=groups,arms=arms))
    j=0
    for task in ('doc','chart'):
        for r in e.iterate(task,0,96):
            z=one(m,r,groups,arms)
            write(d/f'i{j:04d}.json',z);j+=1
            print(j,task,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',j)
if __name__=='__main__':main()