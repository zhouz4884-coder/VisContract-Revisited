"""Choose real sources, requiring exactly matched retained source bandwidth at each page length."""
import math,numpy as np
def allocate(values,prices,capacity):
    assert len(values)==len(prices)
    table={0:(0.,())}
    for i,(v,c) in enumerate(zip(values,prices)):
        assert np.isfinite(v)
        for n,(tar,idx) in list(table.items()):
            price=n+c;t=tar+float(v);z=idx+(i,)
            if price<=capacity and (price not in table or t>table[price][0] or (t==table[price][0]and z<table[price][1])):
                table[price]=t,z
    out=table[capacity][1]
    assert sum(prices[i]for i in out)==capacity
    return list(out)
def select(meta,cal):
    calls=meta['owner'];prices=meta['price'];cap=meta['bill']['global']
    n=len(prices)
    def sum_by_owner(scores):
        return np.bincount(calls,weights=scores,minlength=n)
    areas=dict(depth=np.arange(n,dtype=float)+1,readers=sum_by_owner(np.ones(len(calls))))
    for k in ['mass','var','read']:
        v=np.asarray([x[k]for x in cal],float).mean(0)
        areas[k]=sum_by_owner(v)
        if k=='read':areas['writer']=v[:n]
    areas['joint']=np.asarray([x['source']for x in cal],float).mean(0)
    sets=dict(structural=meta['sources']['global'],local=meta['sources']['equal_cost'])
    sets.update({name:allocate(v,prices,cap)for name,v in areas.items()})
    for ids in sets.values():assert sum(prices[i]for i in ids)==cap
    return dict(sets=sets,measures={k:v.tolist() for k,v in areas.items()},cap=cap)
def costs(meta,selection,N,m):
    nsource=len(meta['price']);prices=meta['price']
    peak=selection['cap']*(N-m)+sum(prices)*m
    equal=peak//sum(prices)
    lengths={'full':[N]*nsource,'even':[equal]*nsource,'even_ind':[equal]*nsource}
    for k,chosen in selection['sets'].items():
        lengths[k]=[N if i in chosen else m for i in range(nsource)]
    lengths['reference']=lengths['structural']
    if meta['shared']:
        glob=meta['sources']['global'];adj=meta['sources']['equal_cost']
        replace=sorted(glob[:-1]+adj[-(prices[-1]//prices[0]):])
        lengths['exchange']=[N if i in replace else m for i in range(nsource)]
    else:lengths['exchange']=lengths['local']
    size={name:int(sum(n*p for n,p in zip(v,prices)))for name,v in lengths.items()}
    assert size['even']==size['even_ind']<=peak and all(s==peak for key,s in size.items()if key not in ('full','even','even_ind'))
    return lengths,size
if __name__=='__main__':
    import prior,itertools
    rng=np.random.default_rng(1228)
    for tag in prior.MODELS:
        c=prior.plan(tag);n=c['n'];k=len(c['price'])
        test=[dict(mass=rng.random(n),var=rng.random(n),read=rng.random(n),source=rng.random(k))for _ in range(12)]
        a=select(c,test)
        for N in (169,256,280,523):
            sizes,bill=costs(c,a,N,math.ceil(N/16))
        print(tag,a['cap'],sizes['exchange'].count(N))
    for n in range(3,10):
        for _ in range(40):
            v=rng.normal(size=n);cost=rng.choice([1,2],size=n).tolist()
            k=sum(cost[:n//2])
            y=max(sum(v[i] for i in range(n) if row[i])for row in itertools.product((0,1),repeat=n)if sum(i*j for i,j in zip(row,cost))==k)
            assert np.isclose(y,sum(v[allocate(v,cost,k)]))
    print('verified 280 exact fixed-cost cases')