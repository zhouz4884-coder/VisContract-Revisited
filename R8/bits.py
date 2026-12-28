"""Per-owner rate allocation. Deterministic scalar codebooks with chronological channel centering."""
import numpy as np,hashlib,math,functools
OPTIONS=tuple((i,j)for i in range(2,7)for j in range(2,7))
@functools.lru_cache(None)
def codebook(b):
    K=2**b
    # Unit normal centroidal Voronoi iteration. No model data.
    x=np.linspace(-math.sqrt(b*1.7),math.sqrt(b*1.7),K)
    for _ in range(600):
        edges=(x[:-1]+x[1:])*.5
        pdf=np.r_[0,np.exp(-edges**2/2)/math.sqrt(2*math.pi),0]
        cdf=np.array([0.]+[.5*math.erfc(-q/math.sqrt(2))for q in edges]+[1.])
        y=-np.diff(pdf)/np.diff(cdf)
        if abs(x-y).max()<1e-10:break
        x=y
    return x.astype('float32')
def tariff(v):
    p=v['price'];unit=min(p)
    w=[b//unit for b in p];assert all(a*unit==b for a,b in zip(w,p))
    return w,6*sum(w)
def solve(v,a):
    w,cap=tariff(v);a=np.asarray(a,float)
    assert a.shape==(len(w),len(OPTIONS))and np.isfinite(a).all() and np.all(a>=0)
    # At fixed rate, only one (K,V) pair can be optimal locally.
    table={0:(0.,())}
    for i,p in enumerate(w):
        costs={}
        for j,x in enumerate(OPTIONS):
            b=sum(x)*p
            if b not in costs or a[i,j]<costs[b][0]:costs[b]=(a[i,j],x)
        new={}
        for f,(r,z)in table.items():
            for b,(loss,opt)in costs.items():
                k=f+b
                if k<=cap:
                    c=(r+loss,z+(opt,))
                    if k not in new or c<new[k]:new[k]=c
        table=new
    return [list(t)for t in table[cap][1]]
def assign(v,ref,cal):
    n=len(v['price']);w,cap=tariff(v)
    layouts={f'u{i}{j}':[[i,j]for _ in w]for i,j in [(3,3),(4,2),(2,4)]}
    items=np.asarray([x['metric']for x in cal],float)
    authors=np.asarray(v['owner']);count=np.bincount(authors)
    by=lambda t:np.stack([t[:,authors==s].sum(1)for s in range(n)],1).mean(0)
    J=np.array(ref['policy']['measures']['joint']);R=np.array(ref['policy']['measures']['read'])
    W=np.array(ref['policy']['measures']['writer'])
    curves=by(items) # columns: drop plus 25 actual joint perturbations
    def ratio(c):return c[:,1:]/np.maximum(1.e-12,c[:,:1])
    approx=np.array([4.**(-i)+4.**(-j) for i,j in OPTIONS])
    objectives={'raw':curves[:,1:],'credit':ratio(curves)*J[:,None],
        'read':ratio(curves)*R[:,None],'writer':ratio(items[:,:n].mean(0))*W[:,None],
        'joint_rate':J[:,None]*approx[None,:],'prior':np.array([c*(6 if i in v['sources']['global']else 1) for i,c in enumerate(count)])[:,None]*approx[None,:]}
    for name,t in objectives.items():layouts[name]=solve(v,t)
    for z in layouts.values():assert sum(p*sum(x)for p,x in zip(w,z))==cap
    return layouts
def bitpack(ids,b):
    a=np.asarray(ids,dtype=np.uint8).reshape(-1)
    assert len(a)%8==0 and int(a.max())<2**b
    return np.packbits(((a[None,:]>>np.arange(b,dtype=np.uint8)[:,None])&1),bitorder='little').tobytes()
def bitread(buf,b):
    x=np.unpackbits(np.frombuffer(buf,dtype=np.uint8),bitorder='little').reshape(b,-1)
    return np.add.reduce(x<<np.arange(b,dtype=np.uint8)[:,None],axis=0,dtype=np.uint8)
if __name__=='__main__':
    import itertools
    rng=np.random.default_rng(48)
    for b in range(2,7):
        ids=rng.integers(0,1<<b,size=16384,dtype=np.uint8)
        s=bitpack(ids,b);assert len(s)==ids.size*b//8 and np.array_equal(ids,bitread(s,b))
    for t in range(24):
        w=[1,1,1+t%2];v=dict(price=w);a=rng.random((3,25))
        opt=solve(v,a);cost=sum(a[i,OPTIONS.index(tuple(z))] for i,z in enumerate(opt))
        best=min(sum(a[i,j]for i,j in enumerate(seq))for seq in itertools.product(range(25),repeat=3)if sum(w[i]*sum(OPTIONS[j])for i,j in enumerate(seq))==6*sum(w))
        assert abs(best-cost)<1.e-10
    print('packing and 24 exact price optimizations passed')