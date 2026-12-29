"""CPU reference for §6 and §8 in R11_Goal.md. No sample or model access.

Input per model/codec cell: predicted recovery r and residual p [G] from CAL12.
high [48] and raw/corrected [G,48] are U in allow10 DEV order, group by document.
All per-parent indices must be aligned by caller. Do not use this to tune predictions.
"""
import json
import numpy as np

EPS=1e-10

def check(x, shape):
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=shape or not np.all(np.isfinite(x)):
        raise ValueError(f"expected finite array {shape}")
    return x

def summarize(x):
    x=check(x,(48,))
    idx=np.random.default_rng(6122911).integers(0,48,(50_000,48))
    v=x[idx].mean(1)
    q=np.quantile(v,[.025/12,.025,.975,1-.025/12])
    loo=(x.sum()-x)/47
    batches=[float(x[:24].mean()),float(x[24:].mean())]
    nz=int((abs(x)>EPS).sum())
    return dict(mean=float(x.mean()),ordinary=[float(q[1]),float(q[2])],
                adjusted=[float(q[0]),float(q[3])],dev2_dev1=batches,n_nonzero=nz,
                wins=int((x>EPS).sum()),losses=int((x< -EPS).sum()),ties=48-nz,
                min_loo=float(loo.min()),max_loo=float(loo.max()),
                stable_numeric=bool(q[0]>0 and nz>=8 and min(batches)>0 and loo.min()>0))

def cell(r, p, high, raw, corrected):
    k=len(r)
    if k<2:
        raise ValueError('need at least two placement groups')
    r,p=check(r,(k,)),check(p,(k,))
    high=check(high,(48,))
    raw,corrected=check(raw,(k,48)),check(corrected,(k,48))
    actual_r=corrected-raw
    actual_p=high[None,:]-corrected
    if not np.allclose(high[None,:]-raw,actual_r+actual_p,atol=2e-12,rtol=0):
        raise ValueError('group decomposition')
    def extremes(x):
        return (x.max()-x<=EPS,x-x.min()<=EPS)
    rhi,rlo=extremes(r)
    phi,plo=extremes(p)
    tr=actual_r[rhi].mean(0)-actual_r[rlo].mean(0)
    tp=actual_p[phi].mean(0)-actual_p[plo].mean(0)
    assert np.allclose(tp,corrected[plo].mean(0)-corrected[phi].mean(0),atol=2e-12,rtol=0)
    i,j=np.nonzero(((r[:,None]-r)>EPS)&((p-p[:,None])>EPS))
    nr=len(i)
    ar=(actual_r[i]-actual_r[j]).mean(0) if nr else np.zeros(48)
    ap=(actual_p[j]-actual_p[i]).mean(0) if nr else np.zeros(48)
    return dict(R=actual_r.mean(0),T_R=tr,T_P=tp,reverse_R=ar,reverse_P=ap,
                chosen_minus_mean=corrected[plo].mean(0)-corrected.mean(0),
                n_reverse=nr,reverse_pairs=np.stack([i,j],axis=1))

def external(qr,rtb,rtm,qx):
    # X = (Qr + (RTB + RTM)/2 + Qx)/3. Missing cells must fail.
    return {name:(qr[name]+(rtb[name]+rtm[name])/2+qx[name])/3
            for name in ['R','T_R','T_P','reverse_R','reverse_P','chosen_minus_mean']}

def self_test():
    full=np.full(48,90.)
    raw=np.broadcast_to(np.array([60.,70.,80.])[:,None],(3,48))
    y=np.broadcast_to(np.array([90.,75.,82.])[:,None],(3,48))
    a=cell([30,5,2],[0,15,8],full,raw,y)
    assert a['n_reverse']==2
    assert np.all(a['T_R']==28.) and np.all(a['T_P']==15.)
    assert np.all(a['reverse_R']==26.5) and np.all(a['reverse_P']==11.5)
    b=cell([1,1,1],[2,2,2],full,raw,y)
    assert b['n_reverse']==0 and np.all(b['T_P']==0) and np.all(b['T_R']==0)
    c=cell([1,2,3],[1,2,3],full,raw,y)
    assert c['n_reverse']==0
    assert np.allclose(external(a,a,b,b)['T_R'],14.)
    assert not summarize(b['T_R'])['stable_numeric']
    assert summarize(a['T_R'])['stable_numeric']
    assert not summarize(-a['T_R'])['stable_numeric']
    assert not summarize(np.r_[np.ones(24),-np.ones(24)])['stable_numeric']
    assert not summarize(np.r_[np.zeros(47),12.])['stable_numeric']
    try:
        cell([0,1,2],[0,1,2],full,raw[:,:47],y)
    except ValueError:
        pass
    else:
        raise AssertionError('missing page accepted')
    return dict(scope='synthetic scoring tests only',status='PASS',
                cases=['opposite rankings','ties','identical rankings','external weights',
                       'paired bootstrap','two batches','dominant page','missing page'])

if __name__=='__main__':
    print(json.dumps(self_test(),indent=2))
