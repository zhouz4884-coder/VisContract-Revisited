"""Exact optimization of a separable surrogate using no labels or model evaluations."""
from functools import lru_cache
import itertools,numpy as np
def solve(v,b,m,N,B):
    b=np.array(b,dtype=np.int64);v=np.array(v,dtype=np.float64)
    assert np.isfinite(v).all()and v.min()>=0 and set(b.tolist())<={1,2}
    B-=m*int(b.sum())
    assert 0<=B<=(N-m)*sum(b)
    ids=[];sums=[]
    for width in (1,2):
        owners=np.flatnonzero(b==width)
        k=np.arange(m,N)
        delta=(v[owners,None]*N/(k*(k+1))).ravel()
        ix=np.argsort(-delta,kind='stable')
        ids.append(np.repeat(owners,N-m)[ix])
        sums.append(np.r_[0.,np.cumsum(delta[ix])])
    u=np.arange(max(0,(B-len(ids[0])+1)//2),min(B//2,len(ids[1]))+1)
    win=int(u[np.argmax(sums[0][B-2*u]+sums[1][u])])
    k=m+np.bincount(np.r_[ids[0][:B-2*win],ids[1][:win]],minlength=len(b))
    assert k.min()>=m and k.max()<=N and (k-m)@b==B
    return k.tolist()
def schedule(rule,measure,N,m):
    owners=rule['owner'];raw=rule['price'];u=min(raw)
    width=np.array(raw)//u;assert (width*u==raw).all()
    glob=rule['sources']['global'];index=glob[-1];rank=width[index]
    neighbors=rule['sources']['equal_cost'][-rank:]
    counts=np.bincount(owners,minlength=len(width))
    mask=np.isin(np.arange(len(width)),glob)
    out={};bill={}
    for name,step in [('tight',(N-m)//2),('base',N-m)]:
        target=m*sum(width)+step*sum(width[glob])
        bill[name]=int(target*u)
        for key,coeff in dict(even=width,struct=width*mask,fan=width*mask*counts,writer=measure['writer'],sumread=measure['read'],joint=measure['joint']).items():
            out[name+'_'+key]=solve(coeff,width,m,N,target)
        z=np.array(out[name+'_struct']);assert np.array_equal(z,m+step*mask)
        z[index]-=step;z[neighbors]+=step;out[name+'_swap']=z.tolist()
        assert all(int(np.dot(raw,x))==bill[name]for n,x in out.items()if n.startswith(name+'_'))
    out['common_struct']=out['base_struct'];out['common_swap']=out['base_swap']
    out['repeat']=out['tight_struct'];out['full']=[N]*len(width)
    return out,bill
def check():
    rng=np.random.default_rng(6122811)
    for _ in range(600):
        n=rng.integers(2,6);N=rng.integers(3,8);m=rng.integers(1,N)
        w=rng.choice([1,2],size=n);v=rng.integers(0,10,size=n)
        budget=rng.integers(m,N+1,size=n)@w
        z=solve(v,w,m,N,budget)
        f=lambda x:(v*(N/np.array(x)-1)).sum()
        options=np.array(list(itertools.product(range(m,N+1),repeat=n)))
        best=(v*(N/options[options@w==budget]-1)).sum(1).min()
        assert abs(f(z)-best)<1.e-9
    print('600 exhaustive checks passed')
if __name__=='__main__':check()