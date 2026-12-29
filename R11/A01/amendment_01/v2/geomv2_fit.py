"""R11 amendment 01 v2 §5.2. Fit and check nested partition constants on CAL only."""
import numpy as np
from r11_reference import fit_shift, sig, bern

def rounded(x):
    """RNE binary32 -> bfloat16 -> binary64. Finite offsets only."""
    arr=np.asarray(x,dtype='<f4')
    assert np.isfinite(arr).all()
    u=arr.view('<u4')
    up=(u+np.uint32(0x7fff)+((u>>np.uint32(16))&np.uint32(1)))&np.uint32(0xffff0000)
    return up.view('<f4').astype(np.float64)

def validate(pages,readers,codec,plan):
    grid=[];r0=None;H=None
    for j,z in enumerate(pages):
        assert z['j']==j and z['verify']['maxerror']==0 and 1<=z['T']<=4
        p=z[codec]
        order=tuple(map(int,p))
        assert order==tuple(readers)
        out={}
        for layer in order:
            ent=p[str(layer)]
            x,y=(np.asarray(ent[k],np.float64)for k in ('bf','raw'))
            if H is None:H=x.shape[0];r0=ent['G']
            assert x.shape==y.shape==(H,ent['T']*r0) and ent['T']==z['T'] and ent['G']==r0
            assert np.isfinite([x,y]).all() and ent['s']==plan['owner'][layer]
            for h in range(H):out[layer,h]=(x[h],y[h])
        grid.append(out)
    assert len(grid)==12
    return grid,H,r0

def fit_nested(cell,grid,fit,out,write=True):
    """Weights: equal pages and equal heads and positions within a page.
    Exact-fit train KL is checked for monotonicity. Held-out KL is unconstrained.
    All values in nats, KL(Bernoulli(BF)||Bernoulli(raw+offset)).
    """
    pairs=list(grid[0])
    assert len(grid)==12 and all(list(g)==pairs for g in grid)
    groups={'constant':{(-1,-1):pairs},'layer':{},'layer_kv':{p:[p]for p in pairs}}
    for p in pairs:groups['layer'].setdefault((p[0],-1),[]).append(p)
    def concat(names,pages):
        x,y,w=[],[],[]
        for p in names:
            for j in pages:
                a,b=grid[j][p]
                x.append(a);y.append(b);w.append(np.full(len(a),1/len(a)))
        return np.concatenate(x),np.concatenate(y),np.concatenate(w)
    allrows={};err=0.;kl_id=0.
    for drop in range(-1,12):
        fold=fit['all'] if drop<0 else fit['loo'][drop]
        assert fold['drop']==drop
        locked={(r['layer'],r['kv']):r for r in fold['rows']}
        assert list(locked)==pairs
        train=[j for j in range(12)if j!=drop]
        train0=held0=None
        for family,g in groups.items():
            tr=trb=ho=ho_b=grad=bound=0.
            for (layer,kv),sub in g.items():
                a,b,w=concat(sub,train)
                r=fit_shift(a,b,w,limit=8.0)
                c=r['c'];q=float(rounded(c));scale=len(sub)/len(pairs)
                kl_id=max(kl_id,r['identity_err'])
                assert r['identity_err']<1e-10 and r['kl_gain']>=-1e-10
                if not r['boundary']:assert abs(r['grad'])<1e-10
                grad=max(grad,abs(r['grad']));bound+=scale*int(r['boundary'])
                if family=='layer_kv':
                    s=locked[layer,kv]
                    err=max(err,abs(c-s['c']))
                    assert abs(c-s['c'])<1e-10 and float(np.float32(c))==s['stored']==fold['C'][str(layer)][kv]
                    assert q==s['applied'] and s['boundary']==r['boundary'] and s['n']==len(w)
                    assert abs(s['weight']-w.sum())<1e-9
                tr+=scale*np.average(bern(a,b+c),weights=w)
                trb+=scale*np.average(bern(a,b+q),weights=w)
                if drop>=0:
                    x,y,v=concat(sub,[drop])
                    ho+=scale*np.average(bern(x,y+c),weights=v)
                    ho_b+=scale*np.average(bern(x,y+q),weights=v)
                if write:
                    out.put('geomv2_shift.csv',dict(cell=cell,drop=drop,family=family,layer=layer,kv_head=kv,
                            n=len(w),page_normalized_weight=float(w.sum()),fp32=float(np.float32(c)),applied_bf16=q,**r))
            if train0 is not None:assert tr<=train0+1e-11,(family,tr,train0)
            z=dict(cell=cell,drop=drop,family=family,n_params=len(g),train_pages=len(train),train_kl=tr,
                hold_kl=ho if drop>=0 else None,train_kl_bf16=trb,hold_kl_bf16=ho_b if drop>=0 else None,
                gain_train_vs_previous=train0-tr if train0 is not None else None,
                gain_hold_vs_previous=held0-ho if held0 is not None and drop>=0 else None,
                max_abs_grad=grad,boundary_share=bound)
            allrows[drop,family]=z
            if write:out.put('geomv2_nested.csv',z)
            train0=tr;held0=ho
    overview={}
    for family in groups:
        folds=[allrows[j,family]for j in range(12)]
        avg=lambda k:float(np.mean([row[k]for row in folds]))if folds[0][k]is not None else None
        a=allrows[-1,family]
        z=dict(cell=cell,family=family,params=a['n_params'],cal_fit_kl=a['train_kl'],cal_fit_kl_bf16=a['train_kl_bf16'],
            cal_loo_kl=avg('hold_kl'),cal_loo_kl_bf16=avg('hold_kl_bf16'),
            hold_gain_vs_previous=avg('gain_hold_vs_previous'),hold_positive_pages=sum(r['gain_hold_vs_previous']>0
                for r in folds)if family!='constant'else None,cal_fit_boundary=a['boundary_share'],
            cal_loo_boundary=avg('boundary_share'),max_original_c_diff=err,max_fit_identity_error=kl_id)
        if write:out.put('geomv2_nested_summary.csv',z)
        overview[family]=z
    return overview

