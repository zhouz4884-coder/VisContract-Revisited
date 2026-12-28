"""Self-contained after collection. Computes audit statistics only, NOT imported by the allocator."""
import numpy as np,json,sys
from itertools import permutations,combinations
from pathlib import Path
import blocks as b
from selector import make,indices
D=Path(__file__).resolve().parent/'scores'
def rows(n):return json.loads((D/(n+'.json')).read_bytes())['items']
def risk():
    with np.errstate(divide='raise'):
        z={}
        for name,base in [('Safe3',15),('SafeI',7)]:
            records=rows(name)
            loss={}
            for k in records[0]['controls']:
                a=[r['controls'][k] for r in records]
                loss[k]=dict(forced=sum(x['forced'] for x in a),free=sum(x['free'] for x in a),cert=sum(x['certified'] for x in a),
                   exact_path_error=sum(x['forced']!=x['free'] for x in a),root=np.mean([np.sqrt(x['kl']) for x in a]))
                assert all(not x['certified'] or x['forced'] for x in a)
            choice=min(loss,key=lambda k:(-loss[k]['forced'],int(int(k)!=base),loss[k]['root']))
            z[name]=dict(keeper=choice,totals=loss)
    return z
def main():
    x=b.bits.astype(float);ids=b.slice4
    y=np.stack([np.mean(o['tables']['kl'],axis=0) for o in rows('CubeD')]);q=y.mean(0)
    c=3/7.;rad=((x[ids]-c)**2).sum(1);assert np.allclose(rad,12/7)
    gd=np.stack([a['primary']['grad'] for a in rows('GradD')])
    grads=gd.mean(0);sel=b.mask(np.argsort(grads)[:3]);assert sel==7
    # Fixed-weight swap bounds; positive means making i thin instead of j costs more.
    arcs={};kept=set(map(int,ids))
    for i,j in permutations(range(7),2):
        ix=[int(u) for u in ids if x[u,i] and not x[u,j]]
        delta=q[ix]-q[[v^(1<<i)^(1<<j) for v in ix]]
        assert len(delta)==10
        arcs[f'{i}-instead-of-{j}']=[float(delta.min()),float(delta.max())]
        if np.min(delta)>0:kept-=set(ix)
    eta=[]
    for r in range(1,4):
        subset=[int(u) for u in ids if (int(u)^sel).bit_count()==2*r]
        g=(x[subset]-x[sel])@grads
        value=q[subset]-q[sel]
        eta.append(dict(distance=r,min_linear=g.min(),largest_prediction_error=np.max(g-value),actual_worst_deficit=float(max(0,-value.min()))))
    upper=max(0.,max(v['largest_prediction_error']-v['min_linear'] for v in eta))
    assert upper+1e-12>=q[sel]-q[ids].min()
    t=make(gd,3);facts=[]
    for v in t['candidates']:
        opts=[int(u) for u in ids if u//32==v//32]
        best=min(opts,key=lambda k:q[k]);assert len(opts) in (5,10)
        facts.append(dict(tail=int(v//32),size=len(opts),candidate=v,kl=q[v],oracle=best,min_kl=q[best]))
    G=(b.I-b.P1)@q[ids]
    tail=[]
    for i,j in b.pairs:
        t0=(b.I-b.P1)@(x[ids,i]*x[ids,j])
        tail.append(dict(pair=[i,j],fraction=float((G@t0)**2/((G@G)*(t0@t0)))))
    tail.sort(key=lambda z:-z['fraction'])
    # Assignment identities. With affine score and a completely arbitrary tail perturbation,
    # the four-case rule recovers the true optimum without an optimizer over all masks.
    rng=np.random.default_rng(20261228)
    for rep in range(500):
        m=7 if rep%2==0 else 9;k=m//2
        v=rng.normal(size=m);a=rng.normal(size=4);candidate=make(v[None,:],k)['candidates']
        def fn(mask):return v[indices(mask)].sum()+a[mask>>(m-2)]
        assert np.isclose(min(map(fn,candidate)),min(fn(b.mask(z)) for z in combinations(range(m),k)))
    # Fully synthetic proof check: the mean exchange direction for a quadratic multilinear loss
    # over k-1 common compressed blocks equals the gradient gap at tau=(k-1)/(m-2).
    for m,k in [(7,3),(9,4)]:
        A=rng.normal(size=(m,m));A=(A+A.T)/2;np.fill_diagonal(A,0);g=rng.normal(size=m)
        v=g+A.sum(1)*(k-1)/(m-2)
        for i,j in b.pairs:
            diff=np.mean([g[i]-g[j]+sum(A[i,h]-A[j,h] for h in T) for T in combinations([h for h in range(m) if h not in (i,j)],k-1)])
            assert abs(diff-v[i]+v[j])<1e-9
    # Same identity on measured full cube quadratic fit; quantify the effect of terms omitted.
    coeff=np.linalg.lstsq(b.A2,q,rcond=None)[0];A=np.zeros((7,7))
    for i,(a,z) in enumerate(b.pairs):A[a,z]=A[z,a]=coeff[i+8]
    h=coeff[1:8]+A.sum(1)*.4
    result=dict(robust_risk=risk(),swaps=arcs,dominance_remaining=sorted(kept),dominating_pairs=sum(v[0]>0 for v in arcs.values()),per_distance=eta,audit_only_bound=upper,
                best_fiber=facts,tail_fraction=tail,quadratic_exchange_rank=np.argsort(h).tolist(),simulated_checks=500,
                gradient_gap=float(np.diff(np.sort(grads))[2]),default_mask=int(sel))
    (D/'math_checks.json').write_text(json.dumps(result,indent=1,default=lambda x:x.item())+'\n')
    print('dominance',sorted(kept),'bound',upper,'tail',tail[0],'safe',[(k,v['keeper'])for k,v in result['robust_risk'].items()])
if __name__=='__main__':main()
