"""R5 calibration-only robustness audit. No held-out results or labels.
python -B calibration_only.py   (NumPy + stdlib)
"""
import csv, json, itertools, hashlib, sys
from math import comb
from pathlib import Path
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent
R=D.parents[1]
P=R/'results'
TAGS='Q3ILPHG'
SEED=20261228
BOOT=20000

def as_ids(order):
    return ' '.join(str(i) for i in sorted(order))

def pick(v,k):
    return np.sort(np.argsort(v,axis=-1,kind='stable')[...,:k],axis=-1)

def region(A,C,selected):
    # For i selected, j not selected require A_i-A_j + x(C_i-C_j) <= 0.
    lo=0.;hi=1.;left=None;right=None
    for i in selected:
        for j in range(len(A)):
            if j in selected:continue
            den=C[i]-C[j]
            if den==0:
                assert A[i]<=A[j];continue
            boundary=float((A[j]-A[i])/den)
            if den<0 and boundary>lo:lo=boundary;left=(int(i),j)
            if den>0 and boundary<hi:hi=boundary;right=(int(i),j)
    assert lo<=hi
    return dict(low=lo,high=hi,low_witness=left,high_witness=right)

def counterexamples():
    # Truth tables are strictly synthetic and are not queried from an evaluation archive.
    report=[]
    for n,k in [(6,3),(7,3),(8,3),(9,4),(17,7)]:
        def feature(rows,cubic):
            a,b,c,d=rows.T[:4]
            return (a-b)*(c*d-c if cubic else c-d)
        seen=np.vstack((np.zeros((1,n)),np.eye(n),1-np.eye(n),np.ones((1,n))))
        assert not feature(seen,False).any() and not feature(seen,True).any()
        # Evaluate possible first-four coordinates only; no sweep over full layouts.
        feasible=np.array([r for r in itertools.product((0,1),repeat=4) if 0<=k-sum(r)<=n-4])
        h=feature(feasible,False)
        assert h.max()==1 and h.min()==-1
        # In the uniform swap 1 vs 2, the hidden cubic is nonzero iff 3 is chosen and 4 is not.
        tau=(k-1)/(n-2)
        pi3=(k-1)*(k-2)/((n-2)*(n-3))
        v=-2*comb(n-4,k-2)/comb(n-2,k-1)
        assert abs(v-2*(pi3-tau))<1e-12
        report.append(dict(n=n,k=k,scale1_hidden_exchange=v))
    return report


def box_loss(v,lo,hi):
    # Actual worst additive regret on the axis-wise box.
    vv=lo.copy(); vv[v]=hi[v]
    return max(0.,float(hi[v].sum()-np.sort(vv)[:len(v)].sum()))

def box_opt(lo,hi,k,preferred):
    """Exact min-max regret via scalar breakpoints. Prefer nominal when tied."""
    assert np.all(lo<=hi)
    best=preferred; bound=box_loss(preferred,lo,hi)
    for t in np.unique(np.r_[lo,hi]):
        # u_i + (t-u_i)_+ - (t-l_i)_+
        score=np.clip(hi+lo-t,lo,hi)
        v=pick(score,k)
        loss=box_loss(v,lo,hi)
        if loss<bound-1e-12:
            best=v;bound=loss
    return best,bound

def box_check():
    # Synthetic exhaustive small-instance validation only.
    rng=np.random.default_rng(6218)
    rounds=0
    for n in range(4,10):
        for k in range(1,n):
            layouts=np.array(list(itertools.combinations(range(n),k)))
            for draw in range(10):
                lo=rng.normal(size=n);hi=lo+rng.exponential(size=n)
                if draw==0:hi=lo.copy()
                if draw==1:lo=np.floor(lo);hi=np.floor(hi)
                s,b=box_opt(lo,hi,k,pick((lo+hi)/2,k))
                best=min(box_loss(c,lo,hi) for c in layouts)
                assert abs(b-best)<1.e-10
                if n<=6:
                    # Direct corner enumeration, for the selected layout only.
                    vv=np.where(np.array(list(itertools.product([False,True],repeat=n))),hi,lo)
                    exact=(vv[:,s].sum(1)-np.sort(vv,axis=1)[:,:k].sum(1)).max()
                    assert abs(exact-b)<1.e-10
                rounds+=1
    return rounds

def analyze_box(W,k):
    # Per-page score translations cannot affect any true exchange. Center
    # before forming the wider, axis-aligned approximation to the scenario set.
    W=W-W.mean(1,keepdims=True)
    n=len(W);jp=(W.sum(0)-W)/(n-1)
    lo=jp.min(0);hi=jp.max(0)
    base=pick(W.mean(0),k)
    new,bound=box_opt(lo,hi,k,base)
    nominal=W.mean(0)
    assert bound<=box_loss(base,lo,hi)+1.e-11
    def profile(v):
        loo=np.maximum(0.,jp[:,v].sum(1)-np.sort(jp,axis=1)[:,:k].sum(1))
        risk=box_loss(v,lo,hi)
        assert loo.max()<=risk+1e-10
        return dict(ids=as_ids(v),worst_box=risk,max_delete_one=float(loo.max()),
                    mean_delete_one=float(loo.mean()),nominal_loss_gap=float(nominal[v].sum()-nominal[base].sum()))
    return dict(nominal=profile(base),robust=profile(new),low=lo.tolist(),high=hi.tolist())

def calc(tag,expected,idx):
    f=P/f'Cal{tag}.json'
    data=json.loads(f.read_bytes());rr=data['items']
    assert len(rr)==12 and all(r['dup'] and r['teacher_match'] for r in rr)
    # scan.py records whether an extra repeat was run, not a pass/fail flag.
    assert [r['repeat'] for r in rr]==[True]+[False]*11
    assert len({r['image'] for r in rr})==len(rr)
    n=data['env']['G']; k=round(3*n/7); tau=(k-1)/(n-2)
    for r in rr:
        assert len(set(len(v['kl']) for v in r['scores'].values()))==1
    def col(name):return np.array([np.mean(r['scores'][name]['kl']) for r in rr])
    full,low=col('full'),col('low')
    A=np.column_stack([col('single'+str(i))-full for i in range(n)])
    B=np.column_stack([low-col('rescue'+str(i)) for i in range(n)])
    assert np.isfinite(A).all() and np.isfinite(B).all()
    C=B-A
    a=A.mean(0);b=B.mean(0);c=C.mean(0); w=a+tau*c
    assert n*int(expected['width'])==int(expected['layers']) and int(expected['n'])==len(rr)
    assert k==int(expected['k'])
    for name,scores in [('direct',a),('restore',b),('weighted',w),('max_pair',-c)]:
        assert as_ids(pick(scores,2 if name=='max_pair' else k))==expected[name]
    selected=pick(w,k)
    reg=region(a,c,selected)
    assert reg['low']<tau<reg['high']
    D0=low-full-A.sum(1)
    obstruction=C.sum(1)-2*D0
    def summary(z):
        means=z[idx].mean(1)
        return dict(mean=float(z.mean()),median=float(np.median(z)),lo=float(np.quantile(means,.025)),
                    hi=float(np.quantile(means,.975)),min=float(z.min()),max=float(z.max()),
                    count_abs_gt1e_4=int(sum(abs(z)>1e-4)))
    # A large endpoint range can make all the robust weighted variants differ from raw means.
    W=A+tau*C
    nw=(W-W.mean(1,keepdims=True))/np.maximum(np.ptp(W,axis=1,keepdims=True),1e-14)
    weights=dict(direct=A,restore=B,half=(A+B)/2,fixed_third=A+C/3,
                 budget_fraction=A+(k/n)*C,weighted=W,shrink=A+(tau/2)*C,range_scaled=nw)
    methods={}
    paired_boot=pick(W[idx].mean(1),k)
    for key,q in weights.items():
        fit=q.mean(0); chosen=pick(fit,k); drop=(q.sum(0)-q)/(len(q)-1)
        loo=pick(drop,k);boot=pick(q[idx].mean(1),k)
        swaps=(boot[...,None]==chosen).any(1).sum(1)
        choices,ct=np.unique(boot,axis=0,return_counts=True)
        modes=np.argsort(-ct,kind='stable')[:3]
        methods[key]=dict(ids=as_ids(chosen),
           matched_weighted=bool(np.array_equal(chosen,selected)),
           bootstrap_match_weighted=float((paired_boot==boot).all(1).mean()),
           loo_equal=int((loo==chosen).all(1).sum()),
           loo_mean_replaced=float(k-(loo[...,None]==chosen).any(1).sum(1).mean()),
           boot_equal=float((swaps==k).mean()),boot_mean_replaced=float(k-swaps.mean()),
           boot_modes={as_ids(choices[j]):float(ct[j]/BOOT) for j in modes},
           inclusion=(np.bincount(boot.ravel(),minlength=n)/BOOT).tolist())
    assert (np.sort(pick(-C.mean(0),2))==pick(-c,2)).all()
    ib=pick(-C[idx].mean(1),2)
    assert int((pick(-(C.sum(0)-C),2)==pick(-c,2)).all(1).sum())==int(expected['loo'])
    pair_boot=float((ib==pick(-c,2)).all(1).mean())
    # Select the boundary pair at the original fit, then quantify sensitivity for this fixed pair.
    ii,jj=np.argsort(w,kind='stable')[k-1:k+1]
    gap=summary(W[:,jj]-W[:,ii])
    gap.update(inside=int(ii),outside=int(jj),num_reverse=int((W[:,jj]-W[:,ii]<0).sum()))
    grid=[]
    for r in range(1,n):
        wt=pick(a+((r-1)/(n-2))*c,r)
        grid.append(dict(k=r,exact=as_ids(wt),
                         third=as_ids(pick(a+c/3,r)),
                         plain=as_ids(pick(a+(r/n)*c,r)),
                         changed_vs_third=not np.array_equal(wt,pick(a+c/3,r)),
                         changed_vs_plain=not np.array_equal(wt,pick(a+(r/n)*c,r))))
    return dict(tag=tag,model=expected['model'],n=n,k=k,tau=tau,
        source=hashlib.sha256(f.read_bytes()).hexdigest(),
        bootstrap_c_matches_b=float((ib==pick(-B[idx].mean(1),2)).all(1).mean()),
        range=reg,methods=methods,top2_c_loo=int(expected['loo']),top2_c_boot=pair_boot,
        top2_c=as_ids(pick(-c,2)),top2_b=as_ids(pick(-b,2)),
        scale_std_b_div_a=float(np.std(b)/np.std(a)), c_negative=int((c<0).sum()),
        negatives_any_per_page=int((C.min(1)<0).sum()),
        guard_effect=expected['guard']!=expected['direct'],
        exact_quadratic_obstruction=summary(obstruction),
        budget_scan=grid,weakest_selected_pair=gap,box=analyze_box(W,k)),tuple((r['image'],r['qid']) for r in rr)

def main():
    expected={row['tag']:row for row in csv.DictReader((P/'calibration.csv').read_text(encoding='utf-8-sig').splitlines())}
    idx=np.random.default_rng(SEED).integers(12,size=(BOOT,12))
    table={};ids=None
    for tag in TAGS:
        rec,order=calc(tag,expected[tag],idx)
        if ids is None:ids=order
        assert order==ids
        table[tag]=rec
    vals=list(table.values())
    inside=[x for row in vals for x in row['budget_scan'] if 2<=x['k']<=row['n']-2]
    assert len(inside)==41 and not any(x['changed_vs_plain'] for x in inside)
    lo=max(w['range']['low'] for w in vals);hi=min(w['range']['high'] for w in vals)
    assert lo<1/3<hi and lo<.4<hi
    same={k:sum(int(r['methods'][k]['matched_weighted']) for r in vals) for k in vals[0]['methods']}
    result=dict(boot=BOOT,seed=SEED,versions=[sys.version.split()[0],np.__version__],box_synthetic_checks=box_check(),
        shared_interval=[lo,hi],same_as_weighted=same,counterexamples=counterexamples(),details=table)
    (D/'calibration_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('identical',same,'common interval',lo,hi)
    for tag,r in table.items():
        v=r['methods'];u=v['weighted'];s=v['shrink']
        print(tag,'w',u['ids'],'loo',u['loo_equal'],'boot',round(u['boot_equal'],3),
             'shrink',s['ids'],s['loo_equal'],round(s['boot_equal'],3),'pair',round(r['top2_c_boot'],3))
if __name__=='__main__':main()

