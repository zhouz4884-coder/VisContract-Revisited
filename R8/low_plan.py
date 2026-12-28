"""The three Fisher objectives use identical 8 derivative probes. Only the order of aggregation changes."""
import numpy as np,itertools,math
options=tuple(itertools.product(range(1,6),repeat=2))
def solve(price,obj):
    unit=min(price)
    width=[c//unit for c in price];cap=sum(width)*4
    assert np.isfinite(obj).all()and obj.shape==(len(price),25)and obj.min()>=0
    table={0:(0.,())}
    for i,w in enumerate(width):
        cost={}
        for j,(x,y) in enumerate(options):
            b=w*(x+y)
            cost[b]=min(cost.get(b,(float('inf'),())),(obj[i,j],(x,y)))
        nxt={}
        for n,(old,seq) in table.items():
            for s,(new,a) in cost.items():
                if n+s<=cap:nxt[n+s]=min(nxt.get(n+s,(float('inf'),())),(old+new,seq+(a,)))
        table=nxt
    assert sum(w*sum(x) for w,x in zip(width,table[cap][1]))==cap
    return [list(x)for x in table[cap][1]]
def score(v,ref,cal):
    p=v['price'];w=len(p);owner=np.array(v['owner'])
    assert [q['src']for q in cal]==[q['src']for q in ref['cal']]
    def pool(x):return np.stack([x[:,owner==i].sum(1)for i in range(w)],axis=1)
    probes=np.stack([np.array(q['probe'])/math.sqrt(2*q['T']) for q in cal]) # page x layer x probe x 25
    assert probes.shape==(12,v['n'],8,25)
    diag=(probes**2).mean(2)
    joint=np.array(ref['policy']['measures']['joint'])
    conditional=pool(np.array([q['cond']for q in cal])).mean(0)
    total=pool(np.array([q['total']for q in cal])).mean(0)
    objectives={'fisher':(pool(probes)**2).mean((0,2)), 'separate':pool(diag).mean(0),'writer':diag.mean(0)[:w],
       'joint_rate':joint[:,None]*np.array([4.**-a+4.**-b for a,b in options])[None,:],
       'content':joint[:,None]*conditional[:,1:]/np.maximum(conditional[:,:1],1.e-12),
       'response':joint[:,None]*total[:,1:]/np.maximum(total[:,:1],1.e-12),
       'geometry':total[:,1:]}
    layouts={k:solve(p,a)for k,a in objectives.items()}
    for x,y in ((1,3),(2,2),(3,1)):layouts[f'u{x}{y}']=[[x,y] for _ in p]
    return layouts,{k:z.tolist()for k,z in objectives.items()}
if __name__=='__main__':
    r=np.random.default_rng(81228)
    for j in range(24):
        p=[1,1,1+j%2];m=r.random((3,25));plan=solve(p,m)
        best=min(sum(m[i,z]for i,z in enumerate(a))for a in itertools.product(range(25),repeat=3)if sum(c*sum(options[t]) for c,t in zip(p,a))==4*sum(p))
        assert abs(sum(m[i,options.index(tuple(t))]for i,t in enumerate(plan))-best)<1e-9
    print('passed 24 exact cost checks')