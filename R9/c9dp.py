"""Finite menus, signed costs, exact integer amounts, and fixed-anchor deletion audits.

Costs are evaluated independently for each leave-out row. A center action is fixed
before any elimination; actions tie by lexicographic (K,V) order, then source.
"""
import itertools
import json
from pathlib import Path
import numpy as np


def _sorted_menus(menu):
    return all(a and list(map(tuple,a)) == sorted(set(map(tuple,a))) for a in menu)


def solve_many(width, cap, menu, U, S, I=None):
    """U[s]: [runs,A_s]. I[s]: [runs,A_s,A_S]. Returns score and action indices."""
    n, count, h = len(width), len(U[0]), len(menu[S])
    if not _sorted_menus(menu) or not (n == len(menu) == len(U)):
        raise ValueError('Require sorted, unique action menus')
    if any(int(w)!=w or w<=0 for w in width) or int(cap)!=cap or cap<0:
        raise ValueError('Noninteger tariff')
    width, cap = list(map(int, width)), int(cap)
    tables = {}
    cost = np.full((count,h,cap+1), np.inf)
    cost[:,:,0] = 0.
    for i in range(n-1,-1,-1):
        arr = np.asarray(U[i],float)
        assert arr.shape == (count,len(menu[i])) and np.isfinite(arr).all()
        edge = None if I is None or i==S else I[i]
        if edge is not None:
            edge = np.asarray(edge,float)
            assert edge.shape == (count,len(menu[i]),h) and np.isfinite(edge).all()
        new = np.full_like(cost,np.inf)
        best = np.full(cost.shape, -1, np.int16)
        for j, act in enumerate(menu[i]):
            b = width[i]*sum(act)
            if b>cap:continue
            v = slice(j,j+1) if i==S else slice(None)
            extra = arr[:,j:j+1]
            if edge is not None:extra = extra + edge[:,j,:]
            z = extra[:,:,None] + cost[:,v,:cap+1-b]
            incumbent = new[:,v,b:]
            better = z < incumbent
            np.copyto(incumbent,z,where=better)
            np.copyto(best[:,v,b:],j,where=better)
        cost = new
        tables[i] = best
    final = cost[:,:,cap]
    val = final.min(1)
    if not np.isfinite(val).all():
        raise ValueError('Infeasible exact budget')
    row = np.arange(count)
    ans = np.empty((count,n),np.int16)
    rem = np.full(count,cap)
    tied = final==val[:,None]
    for i in range(n):
        opts = tables[i][row[:,None],np.arange(h),rem[:,None]]
        j = np.where(tied, opts, len(menu[i])).min(1)
        assert (j>=0).all() and (j<len(menu[i])).all()
        tied &= opts==j[:,None]
        ans[:,i] = j
        rem -= width[i]*np.asarray(menu[i])[j].sum(1)
    assert not rem.any() and (tied.sum(1)==1).all()
    return val, ans


def solve(width,cap,menu,U,S,I=None):
    val, ix = solve_many(width,cap,menu,[np.asarray(a)[None] for a in U],S,
                         None if I is None else [None if x is None else np.asarray(x)[None] for x in I])
    return float(val[0]),[list(menu[i][j]) for i,j in enumerate(ix[0])]


def contributions(rows):
    a=np.array(rows,float)
    mass=np.abs(a).sum()
    return dict(mean=float(a.mean()), absolute_mean=float(np.abs(a).mean()),
                largest_two_fraction=float(np.sort(abs(a))[-2:].sum()/mass) if mass else None,
                cancellation=float(1.-abs(a.sum())/mass) if mass else None,
                positive=int((a>0).sum()), negative=int((a<0).sum()),
                largest_two=(-abs(a)).argsort(kind='stable')[:2].tolist())


def folds(n):
    drops = [list(t) for k in (0,1,2) if k<n for t in itertools.combinations(range(n),k)]
    weights = np.ones((len(drops),n))
    for r,d in enumerate(drops): weights[r,d]=0.
    return drops,weights/weights.sum(1,keepdims=True)


def mean_cost(A,B):
    if B is None:return None
    return (A@B.reshape(len(B),-1)).reshape(len(A),*B.shape[1:])


def assignments(methods):
    specs = {'CF':('CF',()),'CC':('CC',()),'CG':('CC',('G',)),
             'CH':('CC',('G','R_later')), 'CH_all':('CC',('G','R_all')),
             'CP_unary':('P',()),'CP_pair':('P',('Pc',)),
             'CP':('P',('Pc','R_later')), 'CP_all':('P',('Pc','R_all')),
             'FF_unary':('F',()),'FF_pair':('F',('Fc',)),
             'CF_first':('CF_first',()),'CC_first':('CC_first',()),
             'CG_first':('CC_first',('G_first',))}
    for name in methods:
        if name.startswith('rnd'):
            specs[name+'_unary']=(name,())
            specs[name+'_pair']=(name,(name,))
    return specs


def _stack(pages,key,name,S):
    n=len(pages[0][key][name])
    return [None if key=='I' and i==S else np.array([pg[key][name][i] for pg in pages],float)
            for i in range(n)]


def _evaluate(U,edge,ix,S):
    # One scalar cost per raw page, not a ratio of page means.
    z=sum(u[:,ix[i]] for i,u in enumerate(U))
    if edge is not None:
        z=z+sum(x[:,ix[i],ix[S]] for i,x in enumerate(edge) if i!=S)
    return z


def audit(meta,pages):
    W,cap,menu,S = (meta[k] for k in ('width','cap','menu','S'))
    n=len(pages)
    assert len(set(x['src'] for x in pages))==n
    drops,coefs=folds(n)
    schemes=assignments(pages[0]['U'])
    out=dict(fixed_anchor=True,n=n,drop_pages=drops,methods={},edges={},asymmetry={})
    layouts={}
    for name,(u,links) in schemes.items():
        U=_stack(pages,'U',u,S)
        edge=None
        for link in links:
            q=_stack(pages,'I',link,S)
            edge=q if edge is None else [None if i==S else edge[i]+q[i] for i in range(len(W))]
        Av=[mean_cost(coefs,x) for x in U]
        Ae=None if edge is None else [mean_cost(coefs,x) for x in edge]
        values,a=solve_many(W,cap,menu,Av,S,Ae)
        best=a[0]
        layout=[list(menu[i][j]) for i,j in enumerate(best)]
        layouts[name]=layout
        per=_evaluate(U,edge,best,S)
        assert np.isclose(values[0],per.mean(),rtol=1e-10,atol=1e-12)
        gap=coefs@per-values
        nsw=(a!=best).sum(1)
        detail=dict(proxy=float(values[0]),source_ids=best.tolist(),cost_concentration=contributions(per),
                    page_cost=per.tolist(),leave_ids=a.tolist(),leave_optimum=values.tolist(),
                    fixed_minus_new_opt=gap.tolist())
        for k in (1,2):
            mask=np.array([len(d)==k for d in drops])
            if not mask.any():continue
            detail['omit'+str(k)]=dict(n=int(mask.sum()),different=int((nsw[mask]>0).sum()),
              center_different=int((a[mask,S]!=best[S]).sum()),max_sources=int(nsw[mask].max()),
              worst_in_fold_gap=float(gap[mask].max()),worst_drop=drops[np.where(mask,gap,-np.inf).argmax()])
        if edge is not None:
            actual=sum(x[:,best[i],best[S]] for i,x in enumerate(edge) if i!=S)
            detail['edge_concentration']=contributions(actual)
            if name in ('CH','CH_all','CP','CP_all'):
                target=_stack(pages,'I',links[-1],S)
                pure=sum(x[:,best[i],best[S]] for i,x in enumerate(target) if i!=S)
                detail['R_concentration']=contributions(pure)
        out['methods'][name]=detail
        if name in ('CF','CC'):
            for kind,keep in [('K_ge_V',lambda k,v:k>=v),('V_ge_K',lambda k,v:k<=v)]:
                masks=[[j for j,x in enumerate(src) if keep(*x)] for src in menu]
                mk=[[src[j] for j in keepix] for src,keepix in zip(menu,masks)]
                Uk=[arr[0,idx] for arr,idx in zip(Av,masks)]
                try:
                    val,lo=solve(W,cap,mk,Uk,S)
                except ValueError as exc:
                    if 'Infeasible' not in str(exc):raise
                    val,lo=None,None
                out['asymmetry'][name+'_'+kind]=dict(proxy=val,layout=lo)
    for key in ('G','R_later','R_all','Fc','Pc'):
        all_edges=_stack(pages,'I',key,S)
        entries=[]
        for i,d in enumerate(all_edges):
            if i==S:continue
            v=mean_cost(coefs,d)
            for u in range(v.shape[1]):
                for a in range(v.shape[2]):
                    z=d[:,u,a]
                    if not z.any():continue
                    vv=v[:,u,a]
                    flips=np.sign(vv)!=np.sign(vv[0])
                    entries.append(dict(source=i,action=u,center_action=a,
                                 sign_changes=int(flips.sum()),worst_abs_delta=float(abs(vv-vv[0]).max()),
                                 **contributions(z)))
        out['edges'][key]=entries
    return layouts,out


def summarize(folder):
    d=Path(folder)
    meta=json.loads((d/'meta.json').read_bytes())
    pages=[json.loads(f.read_bytes()) for f in sorted(d.glob('page*.json'))]
    assert len(pages)==meta['count'] and [p['index'] for p in pages]==list(range(len(pages)))
    return audit(meta,pages)


if __name__=='__main__':
    import sys
    paths,report=summarize(sys.argv[1])
    print(json.dumps(paths))

