"""One rate map, different inputs. Cross-objective stress tests after seeing one model's scores."""
import numpy as np,low_plan as lp
def allocation(ref):
    t=ref['prior'];price=t['price'];n=len(price)
    x=ref['policy']['measures'];calls=np.bincount(t['owner'])
    g=np.isin(np.arange(n),t['sources']['global'])
    cost=np.array([4.**-i+4.**-j for i,j in lp.options])
    plans={}
    for name,s in [('joint',x['joint']),('read',x['read']),('writer',x['writer']),('mass',x['mass']),('count',calls),('structure',calls*(1+5*g))]:
        plans[name]=lp.solve(price,np.outer(s,cost))
    for name in ['joint','read','writer','structure']:
        plans[name+'_K']=[row[::-1]for row in plans[name]]
    rng=np.random.default_rng(122803)
    ids=np.arange(n)
    for u in sorted(set(price)):
        loc=np.flatnonzero(np.array(price)==u)
        ids[loc]=rng.permutation(loc)
    plans['shuffle']=[plans['joint'][i]for i in ids]
    plans['uniform']=[[2,2] for _ in range(n)]
    for v in plans.values():assert sum(p*sum(t)for p,t in zip(price,v))==4*sum(price)
    return plans
def normalized(v,records):
    # Derivative probes have heterogeneous size. Equalize their page weights under uniform 2 bits.
    o=np.asarray(v['owner'])
    a=np.stack([np.array(d['probe'])/(2*d['T'])**.5 for d in records])
    y=np.stack([a[:,o==j].sum(1)for j in range(len(v['price']))],1)
    risk=(y*y).mean(2)
    den=risk[:,:,lp.options.index((2,2))].sum(1)
    assert np.all(den>0)
    return lp.solve(v['price'],(risk/den[:,None,None]).mean(0))
