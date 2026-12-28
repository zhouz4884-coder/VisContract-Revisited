"""Independent offline controls and exact head-pricing for the four-anchor comparison."""
import math,numpy as np
import position_plan as pp,value_plan as vp
def gates(v,cal):
    h=v['heads'];p=v['price'];k=len(p)
    cost=np.repeat(np.array(p)//h,h).tolist()
    unit=min(cost)
    cap=(sum(cost)//(4*unit))*unit
    assert len(cal)==12 and len(set(x['src']for x in cal))==12
    grad=np.asarray([x['grad']for x in cal],dtype=np.float64)
    assert grad.shape==(12,v['n'],h)and np.isfinite(grad).all()
    o=np.array(v['owner']);tot=abs(grad).sum((1,2));assert tot.min()>0
    order={}
    for typ,a in [('raw',grad),('unit',grad/tot[:,None,None])]:
        scores={'writer':abs(a[:,:k]).mean(0),
                'abs':np.stack([abs(a[:,o==i]).sum(1).mean(0)for i in range(k)]),
                'shared':np.stack([abs(a[:,o==i].sum(1)).mean(0)for i in range(k)])}
        for name,w in scores.items():
            chosen=vp.allocate(w.reshape(-1),cost,cap)
            assert sum(cost[i]for i in chosen)==cap
            order[typ+'_'+name]=chosen
    return order,cap
def layouts(v,measure,n):
    z,c=pp.layouts(v,measure,n)
    g=v['sources']['global'];p=v['price'];m=math.ceil(n/16)
    # Isolate the two adjacent local sources while holding all globals dense.
    late=g[-1]-1;early=late-1
    assert v['owner'].count(early)==1 and v['owner'].count(late)>1 and p[late]==p[early]
    for name,i in [('local_private',early),('local_shared',late)]:
        z[name]=[n if j in g or j==i else m for j in range(len(p))]
    assert np.dot(z['local_private'],p)==np.dot(z['local_shared'],p)
    return z,c
def specs():
    out={}
    for kind in ['div','exact','ind','grid','cycle']:
        for s in ['flat','equal','last','prev']:
            out[kind+'_'+s]=(kind,s)
    for k in ['private','shared']:out['local_'+k]=('div','local_'+k)
    return out
def anchor(n):return [((2*i+1)*n)//8 for i in range(4)]
def indices(src,n,kind,i,counts,ranks,key_id):
    k=counts[i]
    if k==n:return np.arange(n)
    if kind=='grid':return np.floor((np.arange(k)+.5)*n/k).astype(int)
    if kind=='ind':return np.random.default_rng(key_id(src,i+11)).permutation(n)[:k]
    if kind=='cycle':return np.take(ranks['div'],np.arange(sum(counts[:i]),sum(counts[:i])+k)%n)
    return np.array(ranks[kind][:k])