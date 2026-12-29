"""Independent brute-force and CPU lock tests. Uses only allow10.json metadata and dp10_seen.json."""
from pathlib import Path
import itertools
import hashlib
import json
from unittest.mock import patch
import numpy as np
import dp10 as d


def brute():
    g=np.random.default_rng(6122811)
    tests=0
    for j in range(12):
        n=3;w=[1,2,1+j%2];cap=int(g.integers(10,25))
        values=g.integers(-4,5,(n,25))
        if j==1:values[:]=0
        costs=np.asarray([[v*(k+b) for k,b in d.ACTIONS] for v in w])
        if j%3==0:costs[:,2::3]+=1
        floor=[1] if j%2 else []
        for mode in (False,True):
            def score(z):
                return (sum(int(values[i,j]) for i,j in enumerate(z)),
                    tuple(((-1 if mode else 1)*d.ACTIONS[j][0],d.ACTIONS[j][1])for j in z))
            feasible=[z for z in itertools.product(range(25),repeat=n)
                      if sum(int(costs[i,z[i]]) for i in range(n))==cap
                      and all(d.ACTIONS[z[i]][0]>=2 for i in floor)]
            best=sorted(feasible,key=score)[:2]
            try:r=d.solve(w,cap,values,floor,mode,costs)
            except ValueError:
                assert not best
            else:
                assert r['layout']==[list(d.ACTIONS[t]) for t in best[0]]
                assert r['score']==score(best[0])[0]
                if len(best)==2:
                    assert r['runner']==[list(d.ACTIONS[t]) for t in best[1]]
                    assert r['gap']==score(best[1])[0]-r['score']
            tests+=1
    try:d.solve([2],3,np.zeros((1,25)))
    except ValueError:pass
    else:raise AssertionError('infeasible cost accepted')
    print('exact/runner/tie/negative/unequal cost checks',tests)


def adjacency():
    m=d.spec('B','rot',1.5,[1,2,1],[1],[0,1,2],np.ones((3,25)))
    x=[[1,2],[2,1],[1,2]];expected=[]
    for y in itertools.product(d.ACTIONS,repeat=3):
        if sum(sum(p)*w for p,w in zip(y,m['width']))!=m['cap']:continue
        D=np.asarray(y)-x
        idx=np.flatnonzero((D!=0).any(1))
        if len(idx)==1 and sorted(D[idx[0]])==[-1,1]:expected.append(d.h(y))
        elif len(idx)==2 and all(np.count_nonzero(D[i])==1 and max(abs(D[i]))<=2 for i in idx):
            expected.append(d.h(y))
    assert sorted(expected)==list(d.neighbors(m,x))
    print('direct neighbor enumeration',len(expected))


def lock_cycle(plan,cal):
    rng=np.random.default_rng(2837)
    rules=plan['meta']['rules']
    local={g:{key:{metric:rng.random(12).tolist() for metric in ('alpha','mass','out','mse')}
              for key in plan['endpoints']} for g in rules}
    kl={g:{key:rng.random(12) for key in plan['pool']} for g in rules}
    # In-memory loopback. Touch neither a real lock nor a data directory.
    store={};reader=d._read
    def fetch(p):return store[p] if p in store else reader(p)
    def save(p,payload):
        if p in store:raise FileExistsError(p)
        store[p]=d.canonical(payload)+b'\n'
    with patch.object(d,'_read',fetch),patch.object(d,'_write',save):
        d.lock_local(d.ROOT,plan,local,cal,'1'*64)
        f=d.read_local(d.ROOT)
        assert not any('kl' in x for x in f['predictions'].values())
        final=d.lock_pool(d.ROOT,kl)
        r=d.load(d.ROOT)
        assert d.canonical(final)==d.canonical(r)
        import dp10_plot
        mockprice=[512*w for w in plan['meta']['width']]
        svg,table=dp10_plot.render(r,mockprice,[256,280])
        assert '<svg' in svg and len(table)%len(mockprice)==0
        assert len(r['deploy'])==len(set((x['sha'],x['rule']) for x in r['deploy_all']))
        assert all(d.paid(r['meta'],x['layout'])==r['meta']['cap'] for x in r['deploy'])
        assert all(not pair['old_pair'] for pair in r['pairs'])
        assert len(set(u['b'] for u in r['pairs']))==len(r['pairs'])<=12
        assert len({p['id']for p in r['pairs']})==len(r['pairs'])
        assert len(r['predictions'])==len(r['pairs'])
        path=d.ROOT/'predictions.lock.json'
        store[path]+=b' '
        try:d.load(d.ROOT)
        except ValueError:pass
        else:raise AssertionError('changed lock accepted')
        return len(r['deploy'])


def configs():
    cfg=json.loads(d._read(d.ROOT/'allow10.json'))
    for tag,old in cfg['spec'].items():
        m=old['rule'];w=[a//min(m['price']) for a in m['price']]
        for b in (1.25,1.5,2.):
            z=d.initial(tag,'rot',b,w,m['sources']['global'],old['joint'])
            if b==2:assert z['J']==old['two']
    rng=np.random.default_rng(6122811)
    for tag,codec,b in [('B','rot',1.25),('E','rot',1.5),('M','rtn',1.5),('B','rtn',2.),
                        ('Q','rot',1.25),('Q','rot',1.5)]:
        if tag=='Q':w=[1]*28;g=list(range(28));o=g;joint=None
        else:
            old=cfg['spec'][tag];m=old['rule']
            w=[a//min(m['price']) for a in m['price']]
            g=m['sources']['global'];o=m['owner'];joint=old['joint']
        meta=d.spec(tag,codec,b,w,g,o,joint)
        allrisk=rng.random((12,len(w),25))
        def random():
            x=allrisk.copy()
            x[:,g]=rng.random((12,len(g),25))
            return x
        cf={key:random()for key in meta['rules']} if b!=2 else {}
        if tag!='Q' and codec=='rot':cf['CONST12']=random()
        cc={k:random()for k in meta['rules']} if tag!='Q' and codec=='rot' and b==1.25 else {}
        a=d.make(meta,cf,cc)
        n=lock_cycle(a,cfg['cal'])
        assert len(a['extras'])==64 and len(a['pairs'])==12
        if tag=='Q' and b==1.25:
            x,y=a['layouts']['CF_LS'],a['layouts']['Q_swap']
            assert sum(v!=w for v,w in zip(x,y))==2
            assert min(i for i in range(len(w)) if x[i][0]<y[i][0])==min(i for i,v in enumerate(x) if v[0]==1)
        print('synthetic only',tag,codec,b,meta['cap'],len(a['pool']),len(a['pairs']),n,flush=True)


if __name__=='__main__':
    brute()
    adjacency()
    configs()

