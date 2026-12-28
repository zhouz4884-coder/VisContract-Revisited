"""CPU-only audit of the one historical CubeD summary, with no model or network.
No order, labels or code are imported from the experimental package.
Use Python 3.10+ without -O, numpy >=1.24. See README.md for the distinction
between diagnostic projections and rules using only measured configurations.
"""
from __future__ import annotations
import argparse
import csv
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXPECTED = "08afa895c092796be6d66f493ef0e2f582f0576be96072cc746eecfb5c0cd458"
SCRIPT_HASH = "043a4718fe63fb21e5c62cf172e67063980315e3836e96cee807b074ffb4fe22"
SEED = 20261228
NBOOT = 10000
N_SPLIT_PAIRS = 1024
U = tuple(range(7))
codes = np.arange(128)
bits = ((codes[:,None] >> np.arange(7)) & 1)
levels = bits.sum(1)
valid = codes[levels == 3]
assert valid[0] == 7 and len(valid) == 35
X = bits[valid]
singles = 1 << np.arange(7)
pairs = list(combinations(U,2))
doubles = np.array([(1<<i)+(1<<j) for i,j in pairs])
basis8 = np.r_[0,singles]
basis29 = np.r_[basis8,doubles]
WALSH = (-1.)**(bits@bits.T)
assert np.array_equal(WALSH@WALSH.T,128*np.eye(128))
G = np.column_stack([np.ones(35),X]+[X[:,i]*X[:,j] for i,j in pairs])
A = (X@X.T == 2).astype('int64')
I = np.eye(35,dtype='int64')
Q = (A-12*I)@(A-5*I)
P0 = np.ones((35,35))/35
P2 = Q@(A+3*I)/180
P3 = -Q@A/360
P1 = I-P0-P2-P3
P = np.stack([P0,P1,P2,P3])
assert np.linalg.matrix_rank(G) == 21 and np.linalg.matrix_rank(X) == 7
assert np.allclose(P0+P1,X@np.linalg.pinv(X))
assert np.allclose(P0+P1+P2,G@np.linalg.pinv(G))
assert all(np.allclose(P[i]@P[j],P[i] if i==j else 0) for i in range(4) for j in range(4))


def code(members):
    return sum(1<<j for j in members)


def balanced():
    # 35 quartets x 3 possible common contexts x 3 signed pair contrasts.
    rows=[]
    for a,b,c,d in combinations(U,4):
        group=[]
        for t in combinations(sorted(set(U)-{a,b,c,d}),2):
            heights=[]
            for pairing in (((a,b),(c,d)),((a,c),(b,d)),((a,d),(b,c))):
                plus=[127-code(t+pair) for pair in pairing]
                heights.append(np.isin(valid,plus).astype('int64'))
            group.append([x-y for x,y in combinations(heights,2)])
        rows.append(group)
    data=np.asarray(rows)
    D=data.reshape(-1,35)
    S=np.repeat(data.sum(1,keepdims=True),3,axis=1).reshape(-1,35)
    J=3*D-S
    assert D.shape==(315,35) and np.linalg.matrix_rank(D)==28 and not (D@X).any()
    assert np.array_equal(2*D.T@D,Q)
    assert np.array_equal(2*S.T@S,3*Q@(A+3*I))
    assert np.array_equal(2*J.T@J,-3*Q@A)
    return D


D=balanced()
def fano(order):
    return tuple(sorted(code(order[(j+k)%7] for k in (0,1,3)) for j in range(7)))


designs=sorted(set(fano(p) for p in permutations(U)))
default=designs.index(fano(U))
DIDX=np.searchsorted(valid,np.asarray(designs))
FOPS=[]
for idx in DIDX:
    B=X[idx]
    assert np.array_equal(B.T@B,2*np.eye(7)+1)
    T=((X@B.T-1)/2)@I[idx]
    assert np.allclose(T,X@np.linalg.inv(B)@I[idx])
    assert np.allclose(T[idx],I[idx])
    assert np.isclose(abs(T).sum(1).max(),2)
    FOPS.append(T)
FOPS=np.stack(FOPS)
assert len(FOPS)==30 and np.allclose(FOPS.mean(0),P0+P1)
assert np.allclose((FOPS.transpose(0,2,1)@FOPS).mean(0),I)
assert np.allclose((FOPS.transpose(0,2,1)@P0@FOPS).mean(0),P0+2*P3/7)


def sq(a):
    return np.sum(a*a,axis=-1)


def hist(a):
    return {str(k):int(v) for k,v in zip(*np.unique(a,return_counts=True))}


def quant(a):
    return np.quantile(a,[.025,.5,.975]).tolist()


def paired(d,boot):
    return dict(mean=float(d.mean()),median=float(np.median(d)),
                page_ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist(),
                lower=int((d<0).sum()),higher=int((d>0).sum()),tied=int((d==0).sum()),
                most_favorable_page_index=int(d.argmin()),
                most_favorable=float(d.min()),least_favorable=float(d.max()),
                excluding_most_favorable=float((d.sum()-d.min())/(len(d)-1)))


def spectral(Y):
    y=Y.mean(0)
    C=Y@WALSH/128
    a=np.array([sq(C.mean(0)[levels==i]) for i in range(1,8)])
    b=np.array([np.mean(sq(C[:,levels==i])) for i in range(1,8)])
    assert np.isclose(a.sum(),y.var()) and np.isclose(b.sum(),Y.var(1).mean())
    Z=Y[:,valid]
    z=Z.mean(0)
    ma=np.array([sq(v@z) for v in P[1:]])
    mi=np.array([sq(Z@v).mean() for v in P[1:]])
    assert np.isclose(ma.sum(),sq(z-z.mean()))
    assert np.isclose(mi.sum(),sq(Z-Z.mean(1,keepdims=True)).mean())
    # Exact additive-nuisance cancellation and cubic sensitivity checks.
    forms=(D@z).reshape(35,3,3)
    fixed=np.repeat(forms.mean(axis=1,keepdims=True),3,axis=1)
    assert np.isclose(np.sum(fixed**2),30*ma[1])
    assert np.isclose(np.sum((forms-fixed)**2),60*ma[2])
    return dict(cube_walsh_fraction_of_mean=(a/a.sum()).tolist(),cube_walsh_fraction_by_mean_energy=(b/b.sum()).tolist(),
                slice_order_sq_of_mean=ma.tolist(),slice_order_sq_per_page_avg=mi.tolist(),
                slice_fraction_of_mean=(ma/ma.sum()).tolist(),slice_fraction_by_mean_energy=(mi/mi.sum()).tolist(),
                slice_alignment_ratio=np.divide(ma,mi,out=np.zeros_like(ma),where=mi>1e-20).tolist(),
                balanced_contrasts_rms=float(np.sqrt(np.mean(forms**2))),
                balanced_contrasts_max=float(np.max(abs(forms))),
                mean_background_sq=float(np.sum(fixed**2)),changing_background_sq=float(np.sum((forms-fixed)**2)))


def cube_faces(Y):
    # Reconstruction from the full 128 scores, including all 32 contexts per pair.
    C=Y.mean(0)@WALSH/128
    out=[];allvals=[]
    for i,j in pairs:
        ctx=codes[(codes&((1<<i)+(1<<j)))==0]
        d=Y[:,ctx+(1<<i)+(1<<j)]-Y[:,ctx+(1<<i)]-Y[:,ctx+(1<<j)]+Y[:,ctx]
        av=d.mean(0)
        assert np.isclose(av.mean(),4*C[(1<<i)+(1<<j)])
        assert np.isclose(av.var(),16*sq(C[(bits[:,i]==1)&(bits[:,j]==1)&(levels>2)]))
        out.append(dict(blocks=[i,j],mean=float(av.mean()),std=float(av.std()),
                        minimum=float(av.min()),maximum=float(av.max()),positive=int((av>1e-6).sum()),
                        negative=int((av< -1e-6).sum())))
        allvals.append(d)
    changes=np.concatenate([Y[:,codes[bits[:,i]==0]+(1<<i)]-Y[:,codes[bits[:,i]==0]] for i in U],axis=1)
    dt=np.concatenate(allvals,axis=1)
    return dt,dict(by_pair=out,positive_of_672=int((dt.mean(0)>1e-6).sum()),
                   negative_of_672=int((dt.mean(0)< -1e-6).sum()),
                   user_low_actions_improve_of_448=int((changes.mean(0)< -1e-6).sum()),
                   pairs_reversing_sign=int(sum(t['positive']>0 and t['negative']>0 for t in out)))


def generate(Y,z1,z2):
    base=Y[:,:1]
    singleton=Y[:,singles]-base
    add=base+singleton@X.T
    pair=add.copy()
    for i,j in pairs:
        x=Y[:,(1<<i)+(1<<j)]-Y[:,1<<i]-Y[:,1<<j]+base[:,0]
        pair+=x[:,None]*(X[:,i]*X[:,j])[None,:]
    Z=Y[:,valid]
    one_pair=add+(Y[:,96]-Y[:,32]-Y[:,64]+Y[:,0])[:,None]*(X[:,5]*X[:,6])[None,:]
    data={'single_KL':add,'pair_KL':pair,'tail_pair9':one_pair,
          'single_logits':z1[:,valid],'pair_logits':z2[:,valid],
          'fano7':Z@FOPS[default].T,'proj1_35':Z@(P0+P1),'proj2_35':Z@(P0+P1+P2),
          'all35':Z}
    assert np.max(abs(z1[:,basis8]-Y[:,basis8]))<2.e-5
    assert np.max(abs(z2[:,basis29]-Y[:,basis29]))<2.e-5
    return data,singleton

def extension(Y,p=3/7):
    """Multilinear extension of the *observed discrete loss*, not the network's soft gate."""
    weight=lambda k,total:(p**k)*(1-p)**(total-k)
    center=Y@weight(levels,7)
    g=[]
    for i in U:
        ctx=codes[bits[:,i]==0]
        g.append((Y[:,ctx+(1<<i)]-Y[:,ctx])@weight(levels[ctx],6))
    g=np.column_stack(g)
    step=X-p
    l=center[:,None]+g@step.T
    q=l.copy()
    for i,j in pairs:
        ctx=codes[(bits[:,i]+bits[:,j])==0]
        edge=Y[:,ctx+(1<<i)+(1<<j)]-Y[:,ctx+(1<<i)]-Y[:,ctx+(1<<j)]+Y[:,ctx]
        h=edge@weight(levels[ctx],5)
        q+=h[:,None]*(step[:,i]*step[:,j])[None,:]
    return l,q,g


def stats_fano(Y):
    n=Y.shape[0]
    y=Y.mean(0)
    pred=FOPS@y
    out=pred.argmin(1)
    observed=DIDX[np.arange(30),y[DIDX].argmin(1)]
    assert np.max(abs(pred.mean(0)-y@(P0+P1)))<1e-9
    assert np.isclose(sq(pred-y).mean(),2*sq(y@(I-P0-P1)))
    R=pred-y
    centered_mse=sq(R-R.mean(1,keepdims=True)).mean()
    expected=2*sq(P2@y)+(12/7)*sq(P3@y)
    assert np.isclose(centered_mse,expected)
    s0=pred[default]
    top=s0.argmin()
    weights=FOPS[default][top,DIDX[default]]
    no_support=np.flatnonzero(weights<0)
    z=dict(default_design=list(designs[default]),default_target=int(valid[top]),
           default_prediction=float(s0[top]),default_negative_predictions=int((s0<0).sum()),
           default_terms=[dict(code=int(valid[j]),weight=float(w),actual=float(y[j])) for j,w in zip(DIDX[default],weights)],
           default_measured_best=int(valid[observed[default]]),all30_winners=hist(valid[out]),
           default_fallback_clip_minimum_mask=int(valid[np.maximum(s0,0).argmin()]),
           global_best_hit=int((out==y.argmin()).sum()),
           regret_mean=float(np.mean(y[out]-y.min())),regret_median=float(np.median(y[out]-y.min())),
           regret_max=float(np.max(y[out]-y.min())),worse_than_old=int((y[out]>y[0]).sum()),
           predicted_selection_bias=float(np.mean(pred[np.arange(30),out]-y[out])),
           measured_only_regret_mean=float(np.mean(y[observed]-y.min())),
           centered_total_error= float(centered_mse),centered_formula=float(expected),
           raw_mean_bias_inf=float(np.max(abs(pred.mean(0)-P1@y-P0@y))),
           # Leverage of the most extreme calibrated point in the default extrapolation.
           negative_weight_masks=[int(valid[DIDX[default][k]]) for k in no_support],
           ideal_singleton_enriched_gap=float(y[DIDX[default]].min()-y.min()))
    table=[dict(masks=" ".join(map(str,designs[i])),is_default=i==default,
          predicted_best=int(valid[j]),predicted_score=float(pred[i,j]),true_score=float(y[j]),
          regret=float(y[j]-y.min()),measured_only=int(valid[observed[i]]),
          n_negative=int((pred[i]<0).sum()),sup_error=float(np.max(abs(pred[i]-y))))
        for i,j in enumerate(out)]
    return z,table


def empirical_choices(train,proxies,singleton,gradients,base_kl):
    # train is a weight matrix: n-splits by n-pages, row sums 1.
    estimated={k:train@v for k,v in proxies.items()}
    truth=estimated["all35"]
    choice={k:v.argmin(1) for k,v in estimated.items()}
    choice["old7"]=np.zeros(len(train),dtype=int)
    choice["fano_seen7"]=DIDX[default][truth[:,DIDX[default]].argmin(1)]
    choice["fano_clipped_tie_lowest"]=np.maximum(estimated["fano7"],0).argmin(1)
    # Exploratory shortlist: units of computation are masks per calibration page; the list
    # is selected once for a calibration cohort, not from any held-out score.
    shifted=train@singleton
    # Exploratory sensitivity checks only, not pre-specified primary selection.
    size=(train[0]>0).sum()
    assert np.all((train>0).sum(1)==size)
    idx=np.flatnonzero(train.ravel()).reshape(len(train),size)%train.shape[1]
    for name,raw in [("single_KL",singleton),("G_primary",gradients)]:
        beta=raw-raw.mean(1,keepdims=True)
        norm=np.linalg.norm(beta,axis=1,keepdims=True)
        direction=np.divide(beta,norm,out=np.zeros_like(beta),where=norm>1.e-14)
        choice[name+"_direction"]=((train@direction)@X.T).argmin(1)
        choice[name+"_median"]=(np.median(raw[idx],axis=1)@X.T).argmin(1)
    choice["single_KL_raw_median"]=(np.median((singleton+base_kl[:,None])[idx],axis=1)@X.T).argmin(1)
    # Exploratory local search with a limited number of directly checked alternatives.
    for name in ('G_primary','G_primary_direction','old7'):
        start=choice[name]
        candidates=A[start].astype(bool)
        ranking=(train@gradients)@X.T
        sequence=np.argsort(np.where(candidates,ranking,np.inf),axis=1,kind='stable')
        for k in ((1,3,12) if name!='old7' else (12,)):
            trial=np.column_stack([start,sequence[:,:k]])
            best=truth[np.arange(len(train))[:,None],trial].argmin(1)
            choice[name+f"_probe{k}"]=trial[np.arange(len(train)),best]
    protect=np.argsort(-shifted,axis=1,kind="stable")[:,:3]
    available=~X[None,:,:].repeat(len(train),0)[np.arange(len(train))[:,None],:,protect].any(axis=1)
    assert np.all(available.sum(1)==4)
    choice["protect3_plus4"]=np.where(available,truth,np.inf).argmin(1)
    s=np.fromiter((code(a) for a in protect),dtype=int)
    # Additional verification reads the predicted candidate + baseline only.
    # Require the measured calibration difference to beat 7 by one or two standard errors.
    for name in ("fano7","protect3_plus4"):
        for guard in (0,2):
            j=choice[name]
            d=(proxies['all35'][:,j]-proxies['all35'][:,:1]).T
            mu=(train*d).sum(1)
            m=(train>0).sum(1)
            se=np.sqrt((train*(d-mu[:,None])**2).sum(1)/np.maximum(m-1,1))
            choice[f'{name}_verify{guard}se']=np.where(mu< -guard*se,j,0)
    return choice,s


def assess_splits(Y,proxies,singleton,gradients,base_kl,train,test):
    choices,sets=empirical_choices(train,proxies,singleton,gradients,base_kl)
    test_response=test@Y
    result={}
    for name,s in choices.items():
        loss=test_response[np.arange(len(s)),s]
        delta=loss-test_response[:,0]
        result[name]=dict(mask_hist=hist(valid[s]),held_out_mean=float(loss.mean()),
             delta_vs_old=float(delta.mean()),split_delta_quantiles=quant(delta),
             n_better=int((delta< -1.e-12).sum()),n_worse=int((delta>1.e-12).sum()),
             n_equal=int((abs(delta)<=1.e-12).sum()),max_held_out_delta=float(delta.max()),
             worst_index=int(delta.argmax()),worst_selection=int(valid[s[delta.argmax()]]))
    return result,hist(sets)


def local_landscape(y,grad):
    step=np.where(A+I,y[None,:],np.inf).argmin(1)
    local=valid[(y[:,None]<np.where(A,y[None,:],np.inf)).all(1)]
    idx=np.arange(35)
    greedy=[]
    for k in range(4):
        idx=step[idx]
        greedy.append(dict(step=k+1,n_hit=int(np.sum(y[idx]==y.min())),worst_gap=float(y[idx].max()-y.min())))
    vals=[]
    for i,j in permutations(U,2):
        c=np.array([code(z) for z in combinations(sorted(set(U)-{i,j}),2)])
        d=y[np.searchsorted(valid,(1<<j)+c)]-y[np.searchsorted(valid,(1<<i)+c)]
        vals.append(dict(i=i,j=j,minimum=float(d.min()),maximum=float(d.max()),n_positive=int((d>0).sum())))
    discard={int(m) for m in valid if any(v["minimum"]>0 and not (int(m)&(1<<v["i"])) and
           (int(m)&(1<<v["j"])) for v in vals)}
    fit=X@grad
    start=fit.argmin()
    rem=y-fit
    gap=fit-fit[start]
    distance=(abs(X-X[start]).sum(axis=1)//2)
    bounds=[]
    for exchanges in (1,2,3):
        other=np.flatnonzero(distance==exchanges)
        gamma=float(gap[other].min())
        advantage=float(rem[start]-rem[other].min())
        bounds.append(dict(swaps=exchanges,minimum_linear_cost=gamma,
                  largest_harmful_residual_shift=advantage,
                  retrospective_bound=max(0.,advantage-gamma),
                  empirical_worst_regret_at_radius=float(y[start]-y[other].min())))
    delta=[dict(code=int(valid[index]),gradient_change=float((X[index]-X[0])@grad),
                observed=float(y[index]-y[0])) for index in np.flatnonzero(A[0])]
    delta.sort(key=lambda v:v['gradient_change'])
    assert y[start]-y.min()<=max(v["retrospective_bound"] for v in bounds)+1e-10
    return dict(local_minimum=local.tolist(),steps=greedy,old_neighbors=delta,
                gradient_origin=int(valid[start]),post_hoc_bounds_by_exchange_count=bounds,
                not_strictly_dominated=sorted(set(map(int,valid))-discard),ordered_exchanges=vals)


def tail_analysis(Y):
    y=Y.mean(axis=0)
    # Partial R^2 for one residualized pair, not an additive attribution across pairs.
    nonadd=y-(P0+P1)@y
    quadratic=P2@y
    scan=[]
    for i,j in pairs:
        v=X[:,i]*X[:,j]
        orth=v-(P0+P1)@v
        beta=float(orth@nonadd/(orth@orth))
        fit=orth*beta
        scan.append(dict(pair=[i,j],coefficient=beta,quadratic_share=float(sq(fit)/sq(quadratic)),
                         nonadditive_share=float(sq(fit)/sq(nonadd))))
    scan.sort(key=lambda x:-x["quadratic_share"])
    tag=X[:,5]*X[:,6]
    assert np.all(tag[y.argsort()[-5:]]==1)
    # Fano plus one additional mask. Test all admissible eighth layouts and
    # separately report a reproducible rule that takes the numerically smallest.
    all_runs=[];lowest=[];old_fit=[]
    for k,T in enumerate(FOPS):
        residual=tag-T@tag
        options=np.flatnonzero(np.abs(residual)>1e-9)
        assert len(options)==16
        base=T@y
        old_fit.append((np.std(base-y),y[base.argmin()]-y.min()))
        for a in options:
            correction=(y[a]-base[a])/residual[a]
            z=base+correction*residual
            assert np.allclose(z[DIDX[k]],y[DIDX[k]]) and np.isclose(z[a],y[a])
            rec=(np.std(z-y),y[z.argmin()]-y.min())
            all_runs.append(rec)
            if a==options[0]:lowest.append(rec)
    def show(v):
        return dict(count=len(v),mean_centered_rmse=float(np.mean(v,axis=0)[0]),
                    mean_regret=float(np.mean(v,axis=0)[1]))
    return dict(scan=scan,worst_five=valid[y.argsort()[-5:]].tolist(),
        low_both_range=[float(y[tag==1].min()),float(y[tag==1].max())],
        other_range=[float(y[tag==0].min()),float(y[tag==0].max())],
        original=show(old_fit),extra_lowest=show(lowest),extra_all=show(all_runs))


def describe(Z):
    return {'mean':float(Z.mean()),'rms':float(np.sqrt((Z*Z).mean())),'median':float(np.median(Z)),
        'min':float(Z.min()),'max':float(Z.max())}


def faces_check(items,faces_kl,faces_h):
    a=np.asarray([x["faces"] for x in items])
    assert a.shape==(len(items),672,5)
    gap=float(np.max(np.abs(faces_kl-a[...,0])))
    assert gap<1e-4 and np.max(abs(a[:,:,0]-a[:,:,1]-a[:,:,2]))<1e-4
    assert np.max(abs(faces_kl-faces_h-a[...,4]))<1e-4
    pooled={}
    for name,data in [('per_page',a),('domain_mean',a.mean(0))]:
        total,forward,metric,mix,offset=[data[...,i] for i in range(5)]
        pooled[name]=dict(total=describe(total),functional=describe(forward),metric=describe(metric),
            mixed_logit_variance=describe(mix),teacher_shift=describe(offset),
            functional_dot_total_fraction=float((forward*total).sum()/(total**2).sum()),
            metric_dot_total_fraction=float((metric*total).sum()/(total**2).sum()),
            opposite_sign_fraction=float((metric*forward<0).mean()))
    return dict(max_face_reconstruction_gap=gap,aggregates=pooled)

GRAD_HASH="81cbe7c7c9751700da9b9ac1ee9fc6d526b1a1f3e379c54bc0433dd467c2de02"
def gradient_data(obj,grad):
    assert all(obj["env"][s]==grad["env"][s] for s in ['revision','torch','dtype','cfg','weights','source','code','versions','gpu','cuda','python'])
    assert grad["env"]["cube"]==obj["env"]["script"]
    gd={g['qid']:g for g in grad['items']}
    assert len(gd)==len(obj['items'])
    records=[gd[x["qid"]] for x in obj['items']]
    for a,b in zip(obj['items'],records,strict=True):
        assert all(a[t]==b[t] for t in ('page','src','qid','N','m','history'))
        assert b['teacher']==[i[0] for i in a['teacher_top']]
        assert b['k']==3 and b['rho']==3/7
    info=dict(n_aligned=len(gd),first_grad_count=int(sum("first" in g["primary"] for g in records)),
              center_script=grad["env"]["script"],endpoint={},
              hw_same=grad["env"].get("uuid")==obj["env"].get("uuid"))
    # These are actual VJPs of the *mean* over the history of each page.
    grads={}
    for k in ('primary','high','low'):
        obs=[g["primary"] if k=="primary" else g["diagnostic"][k] for g in records]
        g=np.array([z['grad'] for z in obs])
        assert g.shape==(len(gd),7) and np.isfinite(g).all()
        loss=np.array([np.mean(z['loss']) for z in obs])
        basepoint=dict(primary=3/7,high=0.,low=1.)[k]
        # Keep the affine intercept for the score diagnostic. It does not affect rankings.
        grads["G_"+k]=loss[:,None]+g@(X-basepoint).T
        summary=dict(mean_grad=g.mean(0).tolist(),mask=int(valid[grads["G_"+k].mean(0).argmin()]),
                     mean_anchor_loss=float(loss.mean()))
        if k!="primary":
            anchor=0 if k=='high' else 127
            truth=np.array([np.mean(np.asarray(v["tables"]["kl"])[:,anchor]) for v in obj['items']])
            diff=loss-truth
            summary.update(dict(abs_gap_mean=float(np.abs(diff).mean()),
                      abs_gap_max=float(np.abs(diff).max()),n_gap_gt_1e5neg=int((abs(diff)>1e-5).sum())))
        info['endpoint'][k]=summary
    info['grad_ms_median']=float(np.median([z["grad_seconds"]*1000 for z in records]))
    return grads,info


def load_tables(obj,mode):
    def read(key):
        def reduce(y):
            return y[0] if mode=='first' else y.mean(0)
        return np.stack([reduce(np.asarray(x["tables"][key],dtype=float)) for x in obj["items"]])
    return {name:read(name) for name in ("kl","kl_high","teacher_pair","agree","z1","z2")}


def regression_report(pred,Y,weights):
    y=Y.mean(0)
    z=pred.mean(0)
    idx=int(z.argmin())
    choices=(weights@pred).argmin(1)
    difference=z-y
    # Centering removes arbitrary additive prediction offsets.
    return dict(mask=int(valid[idx]),true=float(y[idx]),predicted=float(z[idx]),
            bootstrap_chosen_masks=hist(valid[choices]),regret=float(y[idx]-y.min()),
            actual_rank=int(1+np.sum(y<y[idx])),negative_predictions=int((z<0).sum()),
            pearson=float(np.corrcoef(z,y)[0,1]),
            spearman=float(np.corrcoef(z.argsort().argsort(),y.argsort().argsort())[0,1]),
            centered_rmse=float(difference.std()),centered_sup=float(abs(difference-difference.mean()).max()),
            ex_post_regret_upper=float(np.ptp(difference)),
            sample_micro_rmse=float(np.sqrt(np.mean((pred-Y)**2))))


def write_csv(p,records):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,default=HERE.parent/'scores')
    p.add_argument('--out',type=Path,default=HERE)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    def checked(name,expected):
        blob=(args.inputs/name).read_bytes()
        if sha256(blob).hexdigest()!=expected: raise ValueError("Input version changed: "+name)
        return json.loads(blob)
    obj=checked('CubeD.json',EXPECTED)
    grad=checked('GradD.json',GRAD_HASH)
    assert obj['env']['script']==SCRIPT_HASH
    items=obj['items'];N=len(items)
    assert N==32 and all(len(set(x[k] for x in items))==N for k in ['page','src','qid'])
    assert all(x['history_match'] and 0<=len(x["history"])<=3 for x in items)
    pages=[]
    for j,x in enumerate(items):
        n=x['N'];m=x['m']
        nbytes=lambda t:272*t+2048*((t+127)//128)
        assert m==(n+15)//16 and x['bytes_low']==nbytes(m) and x['bytes_high']==nbytes(n)
        sizes=x['fixed_bytes']+4*((7-levels)*nbytes(n)+levels*nbytes(m))
        assert np.ptp(sizes[valid])==0
        for z in x['tables'].values():
            assert np.shape(z)==(1+len(x['history']),128) and np.isfinite(z).all()
        pages.append(dict(page_index=j,n_visual=n,n_low=m,positions=len(x["history"])+1,charged_bytes=int(sizes[valid][0])))
    grads,ginfo=gradient_data(obj,grad)
    assert ginfo['first_grad_count']==0
    boot=np.random.default_rng(SEED).integers(0,N,size=(NBOOT,N))
    weights=np.zeros_like(boot,dtype=float)
    np.add.at(weights,(np.arange(NBOOT)[:,None],boot),1/N)
    grad_by_id={item['qid']:item for item in grad['items']}
    gradients=np.array([grad_by_id[x['qid']]['primary']['grad'] for x in items])
    centered=gradients-gradients.mean(1,keepdims=True)
    norms=np.linalg.norm(centered,axis=1)
    assert np.all(norms>1.e-14)
    ginfo['centered_norm']=dict(max=float(norms.max()),median=float(np.median(norms)),max_page=int(norms.argmax()),
        max_share=float(norms.max()/norms.sum()),effective_sources_by_norm=float(norms.sum()**2/(norms@norms)))
    gb=(centered/norms[:,None])
    ginfo['normalized_gradient_mean']=gb.mean(0).tolist()
    ginfo['normalized_bootstrap_mask_hist']=hist(valid[((weights@gb)@X.T).argmin(1)])
    for i,t in enumerate(pages):
        t['centered_gradient_norm']=float(norms[i])
    rng=np.random.default_rng(SEED+1)
    folds=np.argsort(rng.random((N_SPLIT_PAIRS,N)),axis=1)[:,:N//2]
    tr=np.zeros((N_SPLIT_PAIRS,N));tr[np.arange(N_SPLIT_PAIRS)[:,None],folds]=2/N
    tr=np.concatenate([tr,2/N-tr]);ts=2/N-tr
    out=dict(CubeD_sha256=EXPECTED,GradD_sha256=GRAD_HASH,cube_script=SCRIPT_HASH,numpy=np.__version__,
             n_pages=N,n_positions=sum(z['positions'] for z in pages),
             positions_per_page=hist([z['positions'] for z in pages]),
             alpha='Teacher KL, minimum. Average positions within page, then equal page weights.',
             design=dict(G_shape=list(G.shape),G_rank=int(np.linalg.matrix_rank(G)),D_shape=list(D.shape),
                         eigenspace_dimensions=[int(round(np.trace(p))) for p in P]),
             boot=dict(seed=SEED,resamples=NBOOT,half_split_pairs=N_SPLIT_PAIRS,half_seed=SEED+1),
             gradient=ginfo)
    tab=[];fano_table=[]
    for mode in ('first','prefix'):
        metrics=load_tables(obj,mode);cube=metrics['kl']
        dt,ctx=cube_faces(cube)
        dh,ctxh=cube_faces(metrics["kl_high"])
        predictions,single=generate(cube,metrics['z1'],metrics['z2'])
        mo,mo2,mg=extension(cube)
        predictions.update(dict(extension1_128=mo,extension2_128=mo2))
        # When evaluating the first token, this is a rule selected on the <=4 mean,
        # not an observed first-token gradient.
        predictions.update(grads)
        Y=cube[:,valid];y=Y.mean(0)
        win=int(y.argmin());winner=int(valid[win]); winner_idx=np.flatnonzero(valid==21)[0]
        # Search masks only in calibration data. All35 here is train-optimal, never item oracle.
        loo,loo_protect=assess_splits(Y,predictions,single,gradients,cube[:,0],(np.ones((N,N))-np.eye(N))/(N-1),np.eye(N))
        split,split_protect=assess_splits(Y,predictions,single,gradients,cube[:,0],tr,ts)
        fano,ft=stats_fano(Y)
        fano_table.extend(dict(mode=mode,**t) for t in ft)
        robust=(weights@Y).argmin(1)
        selection,active=empirical_choices(np.ones((1,N))/N,predictions,single,gradients,cube[:,0])
        access={k:int(valid[v[0]]) for k,v in selection.items()}
        subset=np.flatnonzero((valid&active[0])==0)
        # Candidate-level diagnostics. All use the observed teacher KL for regret.
        report={key:regression_report(val,Y,weights) for key,val in predictions.items()}
        three=np.where(bits[active[0]]==1)[0]
        result=dict(spectrum={name:spectral(metrics[name]) for name in ('kl','kl_high','teacher_pair','agree')},
                   sign_check=ctx,sign_check_high_teacher=ctxh,mask=winner,
                   optimum=float(y[win]),anchor=float(y[0]),worst=float(y.max()),
                   best_diff_old=paired(Y[:,win]-Y[:,0],boot),
                   consensus_mask_bootstrap=hist(valid[robust]),all_in_sample_choices=access,
                   per_page_lower_bound=float(Y.min(1).mean()),per_page_oracle_masks=hist(valid[Y.argmin(1)]),
                   default_fano=fano,predictions=report,loo=loo,half_split=split,
                   protected_blocks_heuristic=dict(protected=three.tolist(),candidate_masks=valid[subset].tolist(),
                       best_mean=float(y[subset].min()),loo_counts=loo_protect,split_counts=split_protect),
                   mean_discrete_single_deltas=single.mean(0).tolist(),
                   extension_gradient=mg.mean(0).tolist())
        result['local']=local_landscape(y,gradients.mean(0))
        result['tail_pair']=tail_analysis(Y)
        if mode=='first': result['first_only_faces']=faces_check(items,dt,dh)
        else:
            pooled=np.vstack([d['tables']['kl'] for d in items]).mean(0)[valid]
            result['token_weighted_diagnostic']=dict(best=int(valid[pooled.argmin()]),
                       best_score=float(pooled.min()),old_score=float(pooled[0]))
        # Independent numeric check of the optimal additive slope on the fixed-size slice.
        fit_slope=np.linalg.pinv(X)@y
        slope=fit_slope-fit_slope.mean()
        g=np.array(ginfo['endpoint']['primary']['mean_grad']);g-=g.mean()
        result['projected_slope']=slope.tolist()
        result['gradient_slope_cosine']=float(g@slope/np.linalg.norm(g)/np.linalg.norm(slope))
        result['mean_top3_cut_gap']=float(np.diff(np.sort(g))[2])
        for j,i in enumerate(valid):
            entry=dict(mode=mode,mask=int(i),low_blocks=','.join(str(v) for v in np.where(bits[i]==1)[0]),
                       observed_mean=float(y[j]),rank=int(1+(y<y[j]).sum()),actual_minus_best=float(y[j]-y.min()),
                       teacher_top_agreement=float(metrics['agree'][:,i].mean()),
                       teacher_margin=float(metrics['teacher_pair'][:,i].mean()),
                       kl_to_high=float(metrics['kl_high'][:,i].mean()),
                       proj_linear=float((P1@y)[j]),proj_quadratic=float((P2@y)[j]),proj_cubic=float((P3@y)[j]))
            entry.update({k:float(z.mean(0)[j]) for k,z in predictions.items() if k!='all35'})
            tab.append(entry)
        for j,record in enumerate(pages):
            record[mode+'_7']=float(Y[j,0]);record[mode+'_21']=float(Y[j,winner_idx])
            record[mode+'_21_minus_7']=float(Y[j,winner_idx]-Y[j,0])
            record[mode+'_page_oracle']=int(valid[Y[j].argmin()])
            record[mode+'_13']=float(cube[j,13])
        out[mode]=result
        print(mode,winner,y[win],y[0],fano['regret_mean'],result['spectrum']['kl']['slice_fraction_of_mean'])
    write_csv(args.out/'slice35.csv',tab)
    write_csv(args.out/'fano30.csv',fano_table)
    write_csv(args.out/'page_deltas.csv',pages)
    (args.out/'spectral_report.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')

if __name__=="__main__":main()

