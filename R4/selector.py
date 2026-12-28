"""Closed-form, constant-candidate layer allocation; independent of the cube auditing code.
Use on a matrix of per-page gate derivatives. One row per calibration page, one column per block.
A mask 1 at i means store block i at low density. No labels or search over k-subsets.
"""
from pathlib import Path
import sys,json,numpy as np
def mask(ix):
    return sum(1<<int(i) for i in ix)
def indices(m):
    return [i for i in range(int(m).bit_length()) if m&(1<<i)]
def make(scores,k):
    g=np.array(scores,dtype=float)
    m,n=g.shape
    assert 0<k<n and np.isfinite(g).all()
    t=g-g.mean(axis=1,keepdims=True)
    s=np.sort(t,axis=1)
    r=s[:,-k:].sum(1)-s[:,:k].sum(1)
    valid=r>1e-9
    z=np.divide(t,r[:,None],out=np.zeros_like(t),where=valid[:,None])
    w=z.mean(axis=0)
    order=np.argsort(w[:-2],kind='stable')
    pool=[]
    for a,b in ((0,0),(1,0),(0,1),(1,1)):
        l=k-a-b
        if 0<=l<=n-2:
            pool.append(mask(order[:l])|(a<<(n-2))|(b<<(n-1)))
    norms=np.linalg.norm(t,axis=1)
    return dict(blocks=n,k=k,pages=m,plain=mask(np.argsort(t.mean(0),kind='stable')[:k]),
        normalized=mask(np.argsort(w,kind='stable')[:k]),candidates=pool,
        manual=(1<<k)-1,max_share=float(norms.max()/max(float(norms.sum()),1e-12)),
        nonconstant=int(valid.sum()),weights=w.tolist())
def choose(stats,observed):
    assert set(observed)==set(stats['candidates'])
    return min(observed,key=lambda k:(observed[k],k))
def apply(path,cal=None):
    rows=json.loads(Path(path).read_bytes())['items']
    data=make([q['primary']['grad'] for q in rows],rows[0]['k'])
    if cal:
        ev=json.loads(Path(cal).read_bytes())['items']
        assert [z['qid'] for z in rows]==[z['qid'] for z in ev]
        assert all(z['duplicate'] for z in ev)
        losses={i:float(np.mean([r['loss'][str(i)] for r in ev])) for i in data['candidates']}
        data.update(chosen=choose(data,losses),calibration=losses)
    return data
if __name__=='__main__':print(json.dumps(apply(*sys.argv[1:]),ensure_ascii=False,indent=1))
