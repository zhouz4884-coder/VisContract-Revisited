"""R11: paired, fixed-parent, frozen-choice statistics. No data discovery or model imports.

The caller supplies U in the declared parent order and whole-unit validity attestations.
Statistical outputs are descriptive on reused documents. A GO is not independent evidence.
"""
from __future__ import annotations
import csv
import functools
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
EPS=1.e-10
SEED=6122911
DRAWS=50000
FLIPS=100000
FAMILY=12
PAGES=48
MODELS=('B','E','N','M','Q')
G=('B_rot','E_rot','N_rot','M_rot')
BE=G[:2]
QR=('Q_rot',)
GR=('B_rtn','M_rtn')
QX=('Q_rtn',)
UNITS=G+QR+GR+QX
PANELS=('A150','A22')
GROUP_COUNTS={'B':3,'E':4,'N':4,'M':4,'Q':7}
NAMES={
    '1':('G','I_IP'),'2':('BE','H_residual'),'3':('BE','H_shift'),'4':('Qr','I_IP'),
    '5':('G','R'),'6':('Qr','R'),'7':('Gr','R'),'8':('Qx','R'),
    '9':('X','T_R'),'10':('X','T_P'),'11':('X','reverse_R'),'12':('X','reverse_P')}
POOLS={'G':G,'BE':BE,'Qr':QR,'Gr':GR,'Qx':QX,'X':QR+GR+QX}
WGT={k:{n:1./len(g) for n in g}for k,g in POOLS.items()}
WGT['X']={'Q_rot':1/3,'B_rtn':1/6,'M_rtn':1/6,'Q_rtn':1/3}
CODES=('00','10','01','11')
METH=('residual','shift')
SLICES={'DEV':slice(None),'DEV2':slice(0,24),'DEV1':slice(24,None)}
CHECK=np.r_[0:4,24:28]
GATES=('F','M','A','E4','E6','E7','E8','P','QH')


def require(test,reason):
    if not test:raise ValueError(reason)


def _f(x):
    x=float(x)
    return x if math.isfinite(x) else None


def _aslist(x):
    return [float(v)for v in x]


def _sign(x):
    a=np.asarray(x)
    return (a>EPS).astype(np.int8)-(a< -EPS).astype(np.int8)


def _vector(v,n,desc='risk',u=False,partial=False):
    x=np.asarray(v,dtype=np.float64)
    require(x.shape==(n,),f'{desc}: expected ({n},), got {x.shape}')
    if partial:
        require(not np.isinf(x).any() and all(i is None or math.isfinite(float(i)) for i in v),
                f'{desc}: use None for unmeasured, not nonfinite numerics')
    else:require(np.isfinite(x).all(),f'{desc}: missing or nonfinite value')
    if u:
        require(not ((x<0)|(x>100+1.e-10)).any(),f'{desc}: U outside [0,100]')
    return x


def _mat(v,k):
    x=np.asarray(v,dtype=np.float64)
    require(x.shape==(k,PAGES)and np.isfinite(x).all(),f'expected finite [{k},48] matrix')
    return x


def extremes(x):
    """Preserve ties including complete equality. Values must already be normalized."""
    a=np.asarray(x,float)
    require(a.ndim==1 and len(a)>0 and np.isfinite(a).all(),'expected finite nonempty prediction')
    return np.where(a.max()-a<=EPS)[0],np.where(a-a.min()<=EPS)[0]


def _ranks(x,eps=EPS):
    x=np.asarray(x,float)
    d=x[:,None]-x
    r=1.+np.sum(d>eps,axis=1)+.5*(np.sum(abs(d)<=eps,axis=1)-1.)
    return r


def _rho(pred,actual):
    a=_ranks(pred);b=_ranks(actual)
    a=a-a.mean();b=b-b.mean()
    t=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/t)if t>0 else None


def _match(pred,actual):
    a=_sign(pred);b=_sign(actual);return float((1+a*b).mean()/2)


def cell(r,p,high,raw,corrected):
    """Primary panel calculation; inputs match the supplied r11_scores.cell API."""
    k=len(r)
    require(k>=2,'need at least two groups')
    r,p=(_vector(x,k)for x in (r,p))
    h=_vector(high,PAGES);a,b=_mat(raw,k),_mat(corrected,k)
    P0=h[None,:]-a
    R=b-a;PC=h[None,:]-b
    require(np.max(np.abs(P0-R-PC))<1.e-10,'P0 != R + PC')
    rhi,rlo=extremes(r);phi,plo=extremes(p)
    tr=R[rhi].mean(0)-R[rlo].mean(0)
    tp=PC[phi].mean(0)-PC[plo].mean(0)
    require(np.max(abs(tp-b[plo].mean(0)+b[phi].mean(0)))<1.e-10,'T_P != U_low-U_high')
    rev=[]
    for i,j in itertools.combinations(range(k),2):
        dr=r[i]-r[j];dp=p[i]-p[j]
        if abs(dr)<=EPS or abs(dp)<=EPS or np.sign(dr)==np.sign(dp):continue
        if dr<0:i,j=j,i
        rev.append([i,j])
    z=np.zeros(PAGES,dtype=np.float64)
    cr=np.mean([R[i]-R[j]for i,j in rev],0) if rev else z.copy()
    cp=np.mean([PC[j]-PC[i]for i,j in rev],0) if rev else z.copy()
    return dict(R=R.mean(0),T_R=tr,T_P=tp,reverse_R=cr,reverse_P=cp,
                chosen_minus_mean=b[plo].mean(0)-b.mean(0),chosen=b[plo].mean(0),worst=b[phi].mean(0),
                reverse_pairs=np.asarray(rev,int).reshape(-1,2),n_reverse=len(rev),
                rhi=rhi,rlo=rlo,phi=phi,plo=plo,per_R=R,per_P=PC,per_P0=P0)


def external(qr,rtb,rtm,qx):
    require(all(v is not None for v in (qr,rtb,rtm,qx)),'all four external cells are required')
    return {name:(qr[name]+(rtb[name]+rtm[name])*.5+qx[name])/3.
            for name in ('R','T_R','T_P','reverse_R','reverse_P','chosen_minus_mean')}


@functools.lru_cache(maxsize=3)
def _draws(n=48,stratified=False):
    require(n in (24,48),'parent count')
    rng=np.random.default_rng(SEED)
    if stratified:
        require(n==48,'stratification requires both batches')
        draws=rng.integers(0,24,(DRAWS,48));draws[:,24:]+=24
    else:draws=rng.integers(0,n,(DRAWS,n))
    draws.flags.writeable=False
    return draws


def _quantiles(vals):
    a,b,c,d=np.quantile(vals,[.025/FAMILY,.025,.975,1-.025/FAMILY])
    return [float(b),float(c)],[float(a),float(d)]


def _signed(x):
    return dict(wins=int((x>EPS).sum()),losses=int((x< -EPS).sum()),ties=int((abs(x)<=EPS).sum()),
                n_nonzero=int((abs(x)>EPS).sum()))


@functools.lru_cache(maxsize=3)
def _counts(n=48,stratified=False):
    dx=_draws(n,stratified)
    m=np.bincount((dx+np.arange(DRAWS)[:,None]*n).ravel(),minlength=DRAWS*n).reshape(DRAWS,n).astype(float)/n
    m.flags.writeable=False
    return m


def signflip(values):
    """Symmetry-of-parent-effects sensitivity, never a replacement for the bootstrap."""
    v=np.asarray(values,dtype=np.float64)
    require(v.shape in ((24,),(48,))and np.isfinite(v).all(),'invalid sign-flip input')
    z=v[np.abs(v)>EPS]
    n=len(z);observed=abs(math.fsum(z))
    exact=n<=18
    N=(1<<n)if exact else FLIPS
    rng=np.random.default_rng(SEED)
    count=0
    for i in range(0,N,4096):
        m=min(4096,N-i)
        if exact:
            signs=((np.arange(i,i+m)[:,None]>>np.arange(n))&1)*2-1
        else:signs=2*rng.integers(0,2,size=(m,n),dtype=np.int8)-1
        total=np.abs(np.einsum('ij,j->i',signs,z))
        count+=int(np.sum(total>=observed-1.e-10))
    return dict(n_nonzero=n,n_draws=N,exact=exact,hits=count,
                p=float(count/N if exact else (count+1)/(N+1)),assumption='symmetric independent parent contrasts under the null')


def summarize(values,technical=True):
    """Ordinary and simultaneous intervals with retained same-seed parent draws."""
    x=_vector(values,PAGES)
    mu=float(x.mean());loodel=(x.sum()-x)/47.
    ci,family=_quantiles(x[_draws()].mean(axis=1))
    stci,stfam=_quantiles(x[_draws(48,True)].mean(axis=1))
    batches=[];panels={}
    for name in ('DEV2','DEV1'):
        a=x[SLICES[name]];c1,c2=_quantiles(a[_draws(24)].mean(1))
        batches.append(float(a.mean()))
        panels[name]=dict(n=24,mean=batches[-1],ordinary=c1,adjusted=c2,**_signed(a),signflip=signflip(a))
    nz=int((abs(x)>EPS).sum());loo=float(loodel.min());upper=float(loodel.max())
    stable=bool(family[0]>0 and nz>=8 and min(batches)>0 and loo>0)
    frag=dict(sparse=nz<8,opposite_batches=batches[0]*batches[1]<0,
              sign_lost_on_deletion=bool(mu>EPS and loo<=EPS or mu< -EPS and upper>= -EPS))
    return dict(n=PAGES,mean=mu,ordinary=ci,adjusted=family,dev2_dev1=batches,
                stratified_ordinary=stci,stratified_adjusted=stfam,**_signed(x),
                min_loo=loo,max_loo=upper,loo=_aslist(loodel),top_idx=int(np.argmax(abs(x))),
                top_value=float(x[np.argmax(abs(x))]),top_abs_share=float(np.max(abs(x))/abs(x).sum())if abs(x).sum()>0 else None,
                stable_numeric=stable,technical_valid=bool(technical),robust=stable and bool(technical),
                fragile=any(frag.values()),fragility=frag,signflip=signflip(x),batches=panels)


def _descriptors(series,*,allci=True):
    """Vectorized summaries, identical resampling index matrix for every parent vector."""
    if not series:return {}
    keys=list(series);matrix=np.stack([_vector(series[k],48)for k in keys],axis=1)
    ans={}
    for block,sl in SLICES.items():
        a=matrix[sl];n=len(a)
        mean=a.mean(0)
        low=mean.copy();high=mean.copy()
        nonconstant=np.flatnonzero(np.ptp(a,axis=0)>0)
        if allci:
            mat=_counts(n)
            for i in range(0,len(nonconstant),64):
                ix=nonconstant[i:i+64]
                # Every draw indexes the same parent across all contrasts. Use weights only for efficiency.
                sample=mat@a[:,ix].copy(order='C')
                lo,hi=np.quantile(sample,[.025,.975],axis=0)
                low[ix],high[ix]=lo,hi
        ans[block]={k:dict(n=n,mean=float(mean[i]),ordinary=([float(low[i]),float(high[i])]if allci else None),
                           **_signed(a[:,i])) for i,k in enumerate(keys)}
    return ans

def _truth(x):
    require(x is None or isinstance(x,(bool,np.bool_)),'gate requires boolean or unknown')
    return None if x is None else bool(x)


def _and(*a):
    parts=[_truth(x)for x in a]
    return False if False in parts else None if None in parts else True


def _or(*a):
    parts=[_truth(x)for x in a]
    return True if True in parts else None if None in parts else False


def _gt(v,t=0.):
    return None if v is None else bool(v>t)


def _upper(v,k):
    return bool(v is not None and v.get('technical_valid',True)and v.get('adjusted')is not None and v['adjusted'][1]<k)


def _evidence(v,threshold=None):
    if v is None or not v['technical_valid']:return None
    return bool(v['robust']and(threshold is None or v['mean']>=threshold))


def decision(primary,signals):
    """Section 8.2. All branches are reachable. Unknown technical evidence cannot be credited.

    Explicitly use three-valued conjunction/disjunction. A known failed necessary condition
    remains false even if another component is unavailable. A technical problem blocks
    a higher GO only if resolving it can still change that level.
    """
    p={str(i):primary.get(str(i),primary.get(i))for i in range(1,13)}
    sig=signals
    Fchecks=dict(interaction=_evidence(p['1'],5.),gain12_positive_both=sig.get('gain12_ok'),
                 at_least_three=sig.get('three_local'))
    F=_and(*Fchecks.values())
    Mchecks=dict(local_F=F,closed_BE=sig.get('closed_BE'),mass_residual=_evidence(p['2']),
                 mass_shift=_evidence(p['3']),closer_residual=_gt(sig.get('closer_residual')),
                 closer_shift=_gt(sig.get('closer_shift')))
    M=_and(*Mchecks.values())
    AC={}
    recovery={}
    for key,pool in [('5','G'),('6','Qr'),('7','Gr'),('8','Qx')]:
        checks=dict(robust_and_size=_evidence(p[key],2.),controls=sig.get('controls',{}).get(pool),
                    C_better_than_negative_C=_gt(sig.get('vs_neg',{}).get(pool)))
        AC[key]=checks;recovery[key]=_and(*checks.values())
    E4=_evidence(p['4'],5.)
    A=recovery['5']
    E={'4':E4,**{k:recovery[k]for k in ('6','7','8')}}
    Pchecks={'TR_X':_evidence(p['9'],1.),'TP_X':_evidence(p['10'],1.),
             'reverse_R':_evidence(p['11']),'reverse_P':_evidence(p['12']),
             'coverage':sig.get('reversed_in_two'),'selection_vs_mean_positive':_gt(sig.get('chosen_X')),
             'Qr_TR':_gt(sig.get('Qr_TR')),'Qr_TP':_gt(sig.get('Qr_TP')),
             'Gr_TR':_gt(sig.get('Gr_TR')),'Gr_TP':_gt(sig.get('Gr_TP'))}
    P=_and(*Pchecks.values())
    qh=sig.get('Q_H_positive95')
    original=_and(M,E4,qh)
    corrected=_and(M,A,_or(E['6'],E['7'],E['8']))
    predictive=_and(M,A,P,E['6'],E['7'])
    mechanism=_or(corrected,original)
    no1=_upper(p['1'],5.) and all(E[k]is False for k in ('6','7','8'))and P is False
    no2=_upper(p['4'],5.)and all(_upper(p[k],2.)for k in ('6','7','8'))and all(_upper(p[k],1.)for k in ('9','10'))
    # A failed primary F renders its secondary mechanism test irrelevant for a NO_GO.
    necessary={'1','4','5','6','7','8','9','10','11','12'}
    if F is not False:necessary.update(('2','3'))
    ready=all(p[k]is not None and p[k]['technical_valid']for k in necessary)
    boundary=bool(sig.get('boundary_confirmed',False))or any(v is True for v in E.values())
    neg=bool((no1 or no2)and ready and not boundary)
    if predictive is True:
        verdict='GO_PREDICTIVE'
    elif predictive is None:
        verdict='TECHNICAL_BLOCK'
    elif mechanism is True:
        verdict='GO_MECHANISM'
    elif mechanism is None:
        verdict='TECHNICAL_BLOCK'
    elif neg:
        verdict='NO_GO_STANDALONE'
    else:verdict='HOLD_SCOPED'
    return dict(verdict=verdict,flags=dict(F=F,M=M,A=A,E=E,P=P),
                gate_details=dict(F=Fchecks,M=Mchecks,recovery=AC,P=Pchecks,Q_H_positive95=qh),
                routes=dict(predictive=predictive,mechanism_same_C=corrected,
                            mechanism_rotation_Q=original,mechanism=mechanism,
                            same_intervention_separate=_and(A,E['6'],E['7']),
                            same_intervention_crossed=_and(A,E['6'],E['7'],E['8']),
                            no_go1=bool(no1),no_go2=bool(no2),technical_ready_no_go=ready,
                            supported_boundary=boundary,no_go=neg),
                signals=signals,blind_inference=False,seed=SEED,draws=DRAWS,family=FAMILY)


def _as_flag(u,key,scope):
    y=u.get(key)
    if isinstance(y,dict):y=y.get(scope)
    return _truth(y) is True


def _is_closed(u,which):
    v=u.get('closed',{});v=v.get(which)if isinstance(v,dict)else v
    return v is True or v=='CLOSED_NATIVE'


def _unpack(u):
    d={}
    for layout,methods in u.items():
        require(isinstance(methods,dict),f'{layout}: expected dictionary of rules')
        d[layout]={}
        for key,val in methods.items():
            if val is None:continue
            k={'NEG':'-C','NEG_C':'-C','negative':'-C','−C':'-C','LS':'0','RTN':'0','ORIG':'0','zero':'ZERO','oracle':'ORACLE'}.get(key,key)
            if k.startswith('nshift'):k=k[1:]
            x=_vector(val,PAGES,f'{layout}/{k}',u=True,partial=True)
            if k in d[layout]:
                require(np.allclose(d[layout][k],x,atol=EPS,rtol=0,equal_nan=True),f'ambiguous alias {layout}/{k}')
            d[layout][k]=x
    return d


def _pick(arms,layout,rule):
    a=arms.get(layout,{}).get(rule)
    if a is None or not np.all(np.isfinite(a)):return None
    return a


def _coverage(arms):
    y=np.array([float(np.mean(x))for x in arms])
    return dict(min_component=float(y.min()),max_component=float(y.max()),
                 floor_limited=bool(np.all(y<=5)),ceiling_limited=bool(np.all(y>=95)))


def _uniform(unit,token):
    u=unit['U'];out={};complexity={};flags={}
    valid=_as_flag(unit,'valid','uniform');isrot=token.endswith('_rot')
    for k in sorted(set(u.get('12',{}))&set(u.get('21',{})),key=lambda x:(x!='0',x)):
        x=_pick(u,'12',k);y=_pick(u,'21',k)
        if x is None or y is None:continue
        out['D_'+k]=y-x
        complexity['D_'+k]=_coverage([x,y])
        if k!='0' and 'D_0'in out:
            out['I_'+k]=out['D_0']-out['D_'+k]
            out['gain12_'+k]=x-_pick(u,'12','0')
            out['gain21_'+k]=y-_pick(u,'21','0')
            complexity['I_'+k]=_coverage([x,y,_pick(u,'12','0'),_pick(u,'21','0')])
        l=_pick(u,'11',k);h=_pick(u,'22',k)
        if l is not None and h is not None:
            out['K_'+k]=.5*(y-l+h-x)
            out['V_'+k]=.5*(x-l+h-y)
            require(np.max(abs(out['D_'+k]-out['K_'+k]+out['V_'+k]))<=1.e-10,(token,k,'edge identity'))
    if 'D_ZERO'in out and 'D_C'in out:
        out['I_C_zero']=out['D_ZERO']-out['D_C']
        out['gain12_C_zero']=u['12']['C']-u['12']['ZERO']
        out['negative21_C_zero']=u['21']['C']-u['21']['ZERO']
        flags['negative21']=bool(np.max(abs(out['negative21_C_zero']))<=EPS)
    for m in METH:
        names=['D_'+m+c for c in CODES]
        if not all(k in out for k in names):continue
        a,b,c,d=[out[k]for k in names]
        out['H_'+m]=c-b
        out['I_'+m]=a-d
        out['proximity_'+m]=abs(c-d)-abs(b-d)
        out['alpha_'+m]=(a-b+c-d)*.5
        out['content_'+m]=(a-c+b-d)*.5
        out['nonadd_'+m]=d-b-c+a
        if 'I_IP'in out:out['I_gap_'+m]=out['I_'+m]-out['I_IP']
        require(np.max(np.abs(out['H_'+m]-(out['alpha_'+m]-out['content_'+m])))<EPS,(token,m,'allocation identity'))
        for layout in ('12','21'):
            eq=all(_pick(u,layout,k) is not None and np.max(np.abs(u[layout][m+cell]-u[layout][k]))<=EPS
                   for cell,k in [('00','0'),('11','IP')])
            flags[m+'_'+layout]=bool(eq)
        complexity['H_'+m]=_coverage([u[x][m+c]for x in ['12','21']for c in CODES])
    flags['closed']=bool(isrot and valid and all(_is_closed(unit,k)for k in ('12','21'))and
                         all(flags.get(m+'_'+k,False)for m in METH for k in ('12','21')))
    p=sorted(k for k in u if k.startswith('Jrot'))
    for rule in ('0','IP'):
        ref=_pick(u,'J',rule)
        if ref is None:continue
        perms=[_pick(u,k,rule)for k in p]
        if perms and all(v is not None for v in perms):
            out['J_minus_rotations_'+rule]=ref-np.mean(perms,axis=0)
            for k,x in zip(p,perms):out['J_minus_'+k+'_'+rule]=ref-x
        for k in ['12','21','CF']:
            x=_pick(u,k,rule)
            if x is not None:out['J_minus_'+k+'_'+rule]=ref-x
    return dict(series=out,technical=valid,closed=flags['closed'],scope=complexity,status=flags)

def _key(panel,side,i=None):
    return panel+'_'+side+(''if i is None else str(i))


def _fetch(data,panel,k,side,rule):
    rows=[_pick(data,_key(panel,side,i),rule)for i in range(k)]
    return None if any(x is None for x in rows)else np.stack(rows)


def _pairwise_diagnostics(pred,real):
    pred,real=np.asarray(pred,float),np.asarray(real,float)
    return dict(spearman=_rho(pred,real),sign_match_half_ties=_match(pred,real),
                predicted_nonzero=int(np.sum(np.abs(pred)>EPS)),real_nonzero=int(np.sum(np.abs(real)>EPS)),
                predicted_positive=int(np.sum(pred>EPS)),real_positive=int(np.sum(real>EPS)),
                n=len(pred))


def _descriptive_placements(a,b,rule,series,rows):
    k=len(a)
    pairs=list(itertools.combinations(range(k),2))
    diff=np.stack([a[i]-a[j]for i,j in pairs])
    series['gap_'+rule]=np.mean(abs(diff),axis=0)
    series['range_'+rule]=a.max(0)-a.min(0)
    med=np.median(a,axis=0)
    series['worst_'+rule]=a.min(0)
    series['best_'+rule]=a.max(0)
    series['mid_from_worst_'+rule]=med-a.min(0)
    series['best_from_mid_'+rule]=a.max(0)-med
    for j,(i,l)in enumerate(pairs):
        v=diff[j]
        rows.append(dict(rule=rule,i=i,j=l,mean_signed=float(v.mean()),absolute_after_mean=float(abs(v.mean())),
                    mean_absolute=float(abs(v).mean()),**_signed(v)))
    means=a.mean(1)
    return dict(after_mean=float(abs(diff.mean(1)).mean()),mean_absolute=float(abs(diff).mean()),pairs=len(pairs),
                min_mean=float(means.min()),median_mean=float(np.median(means)),max_mean=float(means.max()),
                worst_pos=int(np.argmin(means)),best_pos=int(np.argmax(means)),
                worst_mean_shift=float(b.mean(1).min()-a.mean(1).min()),
                best_mean_shift=float(b.mean(1).max()-a.mean(1).max()),
                **_coverage(a))


def _placement_diagnostics(a,b,v0,vc,series):
    per=[];info={}
    for y,z in [('0',a),('C',b)]:
        info[y]=_descriptive_placements(z,b,y,series,per)
        means=z.mean(1)
        hi,lo=extremes(means)
        info[y]['low_group']=lo.tolist();info[y]['high_group']=hi.tolist()
        if y=='0':
            series['old_worst_recovery']=(b-a)[lo].mean(0)
            series['old_best_recovery']=(b-a)[hi].mean(0)
    series['gap_reduction']=series['gap_0']-series['gap_C']
    series['worst_recovery_envelope']=b.min(0)-a.min(0)
    series['best_change_envelope']=b.max(0)-a.max(0)
    if v0 is not None and vc is not None:
        for rule,arr,base in [('0',a,v0),('C',b,vc)]:
            v=base-arr;series['K_priority_'+rule]=v.mean(0)
            series['KV_abs_gap_'+rule]=abs(v).mean(0)
            info[rule].update(KV_absolute_after_mean=float(abs(v.mean(1)).mean()),
                              KV_mean_absolute=float(abs(v).mean()),KV_same_group_pairs=len(a))
            for i,w in enumerate(v):
                per.append(dict(rule=rule,i=i,j=i,mean_signed=float(w.mean()),absolute_after_mean=float(abs(w.mean())),
                         mean_absolute=float(abs(w).mean()),**_signed(w)))
        series['K_priority_change']=series['K_priority_0']-series['K_priority_C']
        series['KV_abs_gap_reduction']=series['KV_abs_gap_0']-series['KV_abs_gap_C']
    return info,per


def _panel(unit,token,panel):
    u=unit['U'];single=unit['single']
    override=unit.get('override',False)
    switched=override.get(panel,False) if isinstance(override,dict)else override
    arms=single if switched else u
    k=GROUP_COUNTS[token[0]];pred=unit.get('pred',{}).get(panel,{})
    groups=unit['groups']
    high=_pick(arms,_key(panel,'H'),'0')
    a=_fetch(arms,panel,k,'K','0');b=_fetch(arms,panel,k,'K','C')
    if switched:
        require(high is not None and a is not None and b is not None,(token,panel,'expanded single comparison incomplete'))
    if high is None or a is None or b is None or 'main'not in pred:
        return dict(series={},methods={},groups=[],scope={},placements={},pairs=[],n_reverse=None,reverse_pairs=[],
                    technical=False,controls=False,available=False,source='single'if switched else 'batch',
                    reason='missing H+, K low, C arm or frozen prediction')
    orig=_pick(arms,_key(panel,'H'),'C')
    v0=vc=None
    if panel=='A22':
        v0=_fetch(arms,panel,k,'V','0');vc=_fetch(arms,panel,k,'V','C')
    # Same-file controls are input attestations, then cross-checked on their stored outcome arrays.
    validation=bool(_as_flag(unit,'valid',panel))
    alt={}
    for rule in ('AVG1','-C','ORACLE','IP1','CONST1','NATIVE'):
        data=_fetch(arms,panel,k,'K',rule)
        if data is not None:alt[rule]=data
    negok=bool(orig is not None and (abs(orig-high)<=EPS).all())
    if panel=='A22':
        negok=bool(negok and v0 is not None and vc is not None and (abs(v0-vc)<=EPS).all())
    controls=bool(_as_flag(unit,'controls',panel)and negok and '-C'in alt)
    main=cell(pred['main']['R'],pred['main']['P'],high,a,b)
    s={key:main[key]for key in ('R','T_R','T_P','reverse_R','reverse_P','chosen_minus_mean','chosen','worst')}
    s.update(high=high,low_0=a.mean(0),low_C=b.mean(0),P=main['per_P'].mean(0),P0=main['per_P0'].mean(0))
    for rule,v in alt.items():
        s['vs_'+rule]=(b-v).mean(0)
        s['gain_'+rule]=(v-a).mean(0)
        s['level_'+rule]=v.mean(0)
        s['remaining_'+rule]=(high-v).mean(0)
    if '-C'in alt:s['vs_neg']=s['vs_-C']
    if orig is not None:s['high_C_minus_0']=orig-high
    if vc is not None and v0 is not None:s['V_C_minus_0']=(vc-v0).mean(0)
    raw=main['per_P0'];rec=main['per_R'];rem=main['per_P']
    placements,details=_placement_diagnostics(a,b,v0,vc,s)
    pg=[];reverse=[]
    for i,j in main['reverse_pairs'].tolist():
        r=rec[i]-rec[j];p=rem[j]-rem[i]
        reverse.append(dict(i=i,j=j,predict_R=float(pred['main']['R'][i]-pred['main']['R'][j]),
                        predict_P=float(pred['main']['P'][j]-pred['main']['P'][i]),
                        true_R=float(r.mean()),true_P=float(p.mean()),dev2_R=float(r[:24].mean()),
                        dev1_R=float(r[24:].mean()),dev2_P=float(p[:24].mean()),dev1_P=float(p[24:].mean())))
    for i in range(k):
        q=dict(i=i,group=groups[i],R_hat=float(pred['main']['R'][i]),P_hat=float(pred['main']['P'][i]))
        small=dict(K0=a[i],KC=b[i],H0=high,P0=raw[i],R=rec[i],P=rem[i])
        if v0 is not None and vc is not None:
            small.update(V0=v0[i],VC=vc[i],K_priority_0=v0[i]-a[i],K_priority_C=vc[i]-b[i])
        for rule,x in alt.items():
            small['K_'+rule]=x[i]
            small['R_'+rule]=x[i]-a[i]
            small['P_'+rule]=high-x[i]
        q['means']={n:float(x.mean())for n,x in small.items()}
        q['ceiling_floor']={n:dict(low=int((x<=5).sum()),high=int((x>=95).sum()))for n,x in small.items()if n in ('K0','KC','H0','V0','VC')}
        q['by_page']={n:_aslist(x)for n,x in small.items()}
        pg.append(q)
    methods={}
    for name,w in pred.items():
        if w is None:continue
        if w.get('R')is None or w.get('P')is None:continue
        p=cell(w['R'],w['P'],high,a,b)
        c=p['chosen']
        info=dict(rhi=p['rhi'].tolist(),rlo=p['rlo'].tolist(),phi=p['phi'].tolist(),plo=p['plo'].tolist(),
                  R=_aslist(w['R']),P=_aslist(w['P']),n_reverse=p['n_reverse'],
                  same_low_as_main=bool(np.array_equal(p['plo'],main['plo'])),all_tie_P=len(p['plo'])==k,
                  all_tie_R=len(p['rlo'])==k)
        info['rank']={}
        for nm,sl in SLICES.items():
            info['rank'][nm]={n:_pairwise_diagnostics(w[n],main['per_'+n][:,sl].mean(1))for n in ('R','P')}
        methods[name]=info
        for n in ('T_R','T_P','chosen_minus_mean','chosen'):
            s['ctrl/'+name+'/'+n]=p[n]
        s['ctrl/'+name+'/net_vs']=main['chosen']-c
    flags={'R':_coverage(np.vstack([a,b])),'T_R':_coverage(np.vstack([a[main['rhi']],a[main['rlo']],b[main['rhi']],b[main['rlo']]])),
           'T_P':_coverage(np.vstack([b[main['phi']],b[main['plo']]])),
           'P':_coverage(np.vstack([b,high]))}
    if len(reverse):
        ids=sorted(set(main['reverse_pairs'].ravel().tolist()))
        flags.update(reverse_R=_coverage(np.vstack([a[ids],b[ids]])),reverse_P=_coverage(b[ids]))
    else:
        flags.update(reverse_R=None,reverse_P=None)
    return dict(series=s,methods=methods,groups=pg,scope=flags,placements=placements,pairs=details,
                n_reverse=len(reverse),reverse_pairs=reverse,technical=validation and negok,
                controls=controls,negative_control=negok,available=True,source='single'if switched else 'batch')

def _read_units(data):
    parents=data['parents']
    require(len(parents)==48 and all(isinstance(x,str) and x for x in parents)and len(set(parents))==48,'need 48 unique, ordered parent identifiers')
    require(set(data['units']).issubset(UNITS),('unknown units',list(set(data['units'])-set(UNITS))))
    cells={}
    for name in UNITS:
        u=data['units'].get(name)
        if u is None:continue
        require(isinstance(u,dict),'unit metadata')
        if 'parents'in u:require(list(u['parents'])==list(parents),('parent order',name))
        groups=u.get('groups')
        require(groups is not None and len(groups)==GROUP_COUNTS[name[0]],('incorrect number of groups',name))
        require(len({json.dumps(g,sort_keys=True)for g in groups})==len(groups),('duplicate groups',name))
        if isinstance(groups[0],(list,tuple)):
            expected={'B':[[4],[9],[14]],'E':[[5],[11],[17],[23]],'N':[[4],[9],[14],[19]],
                      'M':[[4],[9],[14],[19]],'Q':[list(range(4*i,4*(i+1)))for i in range(7)]}
            require([list(g)for g in groups]==expected[name[0]],('expected physical groups in canonical order',name))
        cells[name]=dict(u,U=_unpack(u.get('U',{})),single=_unpack(u.get('single',{})))
    return parents,cells


def _verify_arms(name,u,panel,main):
    k=GROUP_COUNTS[name[0]];tested=['0','C']
    missing=[];extras=[]
    if panel=='uniform':
        tested.extend(['AVG1','-C'])
        if name.endswith('_rot'):tested.extend(['IP','CONST12'])
        for pos in ['12','21']:
            for n in tested:
                if _pick(u['U'],pos,n)is None:missing.append(pos+'/'+n)
            if _pick(u['U'],pos,'ZERO')is None:extras.append(pos+'/ZERO')
            if name.endswith('_rot'):
                for mode in METH:
                    for x in CODES:
                        if _pick(u['U'],pos,mode+x)is None:extras.append(pos+'/'+mode+x)
        return missing,extras
    src=u['single']if main['source']=='single'else u['U']
    for side,ids in [('H',[None]),('K',range(k)),('V',range(k)if panel=='A22' else [])]:
        names=['0','C']
        if side=='K':
            names+=['AVG1','-C','ORACLE']
            if name.endswith('_rot'):names+=['IP1','CONST1']
        for ix in ids:
            pos=_key(panel,side,ix)
            for rule in names:
                if _pick(src,pos,rule)is None:
                    if rule in ('0','C','-C'):missing.append(pos+'/'+rule)
                    else:extras.append(pos+'/'+rule)
    return missing,extras


def _trigger_vectors(u,tab,panel,k):
    """Vectors may contain NaNs for unmeasured positions; no imputation of arms."""
    def get(name,rule):return tab.get(name,{}).get(rule,np.full(PAGES,np.nan))
    h=get(_key(panel,'H'),'0')
    a,b=[np.stack([get(_key(panel,'K',i),r)for i in range(k)])for r in ('0','C')]
    R=b-a;pc=h-b
    y={'R':R.mean(0),'P':pc.mean(0),'P0':(h-a).mean(0)}
    for i in range(k):
        y.update({f'R/{i}':R[i],f'P0/{i}':h-a[i],f'P/{i}':pc[i]})
        if panel=='A22':
            for rule,c in [('0',a),('C',b)]:
                y[f'K_vs_V_{rule}/{i}']=get(_key(panel,'V',i),rule)-c[i]
    vals=u.get('pred',{}).get(panel,{}).get('main')
    if vals:
        r=_vector(vals['R'],k);p=_vector(vals['P'],k)
        hi,lo=extremes(r)
        y['T_R']=R[hi].mean(0)-R[lo].mean(0)
        hi,lo=extremes(p)
        y['T_P']=b[lo].mean(0)-b[hi].mean(0)
        y['chosen_minus_mean']=b[lo].mean(0)-b.mean(0)
        i,j=np.nonzero(((r[:,None]-r)>EPS)&((p-p[:,None])>EPS))
        if len(i):
            y['reverse_R']=(R[i]-R[j]).mean(0)
            y['reverse_P']=(b[i]-b[j]).mean(0)
        else:y['reverse_P']=y['reverse_R']=np.zeros(PAGES)
    return y


def _reverses(x,y):
    return bool(((x>EPS and y< -EPS)or(x< -EPS and y>EPS))and max(abs(x),abs(y))>=2.)


def _trigger_record(x,y,unit,panel,key):
    out=[]
    for sample,ix in [('control8',CHECK),('all48',np.arange(PAGES)),('first_DEV2',CHECK[:4]),('first_DEV1',CHECK[4:])]:
        a,b=x[ix],y[ix]
        if not np.isfinite(a).all()or not np.isfinite(b).all():continue
        dv,dw=float(a.mean()),float(b.mean())
        out.append(dict(unit=unit,panel=panel,metric=key,sample=sample,n=len(ix),batch=dv,single=dw,
                       mean_diff=dw-dv,mean_abs_diff=float(abs(b-a).mean()),different=int(np.sum(abs(b-a)>EPS)),
                       trigger=sample in ('control8','all48') and _reverses(dv,dw),
                       sign_at_least_2=_reverses(dv,dw)))
    return out


def triggers(data):
    """Flag primary task reversals on common checked rows. Use this before deciding to expand.
    Caller may additionally supply verdict_changed=[(unit,panel),...] for any other audited
    decision switch, which also triggers complete paired single replay.
    """
    _,units=_read_units(data)
    rows=[];missing=[];events=[]
    vectors={}
    for unit,u in units.items():
        k=GROUP_COUNTS[unit[0]]
        for panel in PANELS:
            p=u.get('pred',{}).get(panel,{}).get('main')
            if p is None:continue
            ids=set()
            for key in ('R','P'):
                h,l=extremes(_vector(p[key],k))
                ids.update(h.tolist()+l.tolist())
            for i in range(k):
                for mode in ('0','C'):
                    arm=_key(panel,'K',i)
                    v=u['single'].get(arm,{}).get(mode,np.full(PAGES,np.nan))
                    ix=np.arange(PAGES) if i in ids else CHECK
                    if not np.isfinite(v[ix]).all():
                        missing.append(dict(unit=unit,panel=panel,arm=arm,rule=mode,required=len(ix),
                                  missing=ix[~np.isfinite(v[ix])].tolist()))
            a,b=(_trigger_vectors(u,u[source],panel,k)for source in ('U','single'))
            vectors[unit,panel]=(a,b)
            for metric in a:
                rows.extend(_trigger_record(a[metric],b[metric],unit,panel,metric))
    for panel in PANELS:
        for group,c in WGT.items():
            if not all((unit,panel)in vectors for unit in c):continue
            for k in ('R','T_R','T_P','reverse_R','reverse_P','chosen_minus_mean'):
                a,b=[sum(vectors[unit,panel][i][k]*w for unit,w in c.items())for i in (0,1)]
                rows.extend(_trigger_record(a,b,group,panel,k))
    out=set()
    for row in rows:
        if not row['trigger']:continue
        scope=WGT.get(row['unit'],{row['unit']:1.})
        for unit in scope:
            if unit in units:
                out.add((unit,row['panel']))
        events.append(row)
    for unit,panel in data.get('verdict_changed',[]):
        require(unit in units and panel in PANELS,'unknown decision change')
        out.add((unit,panel))
    # Full 48-page main endpoints can already reveal a robustness or sign gate change.
    # Never form a single and batch contrast across different sets of parents.
    for group,c in WGT.items():
        if group not in ('X','Qr','Gr','Qx','G'):continue
        if not all((name,'A150')in vectors for name in c):continue
        keys=['T_R','T_P','reverse_R','reverse_P','chosen_minus_mean'] if group=='X'else ['R']+(['T_R','T_P']if group in ('Qr','Gr')else[])
        for metric in keys:
            vals=[sum(vectors[name,'A150'][i][metric]*w for name,w in c.items())for i in (0,1)]
            if not all(np.isfinite(v).all()for v in vals):continue
            def ok(v):
                if metric=='chosen_minus_mean'or (group!='X'and metric in ('T_R','T_P')):return float(v.mean())>0
                lower=np.quantile(v[_draws()].mean(1),.025/FAMILY)
                size=2 if metric=='R' else 1 if metric in ('T_R','T_P')else 0
                return bool(lower>0 and (abs(v)>EPS).sum()>=8 and min(v[:24].mean(),v[24:].mean())>0 and
                            (v.sum()-v).min()>0 and v.mean()>=size)
            if ok(vals[0])!=ok(vals[1]):
                events.append(dict(unit=group,panel='A150',metric=metric,sample='gate48',batch=ok(vals[0]),single=ok(vals[1]),trigger=True))
                for name in c:
                    if np.max(abs(vectors[name,'A150'][0][metric]-vectors[name,'A150'][1][metric]))>EPS:out.add((name,'A150'))
    return dict(expand=[list(t)for t in sorted(out)],events=events,checks=rows,missing=missing)

def _mixed(scope,items,field):
    if not all(k in items for k in scope):return {}
    keys=sorted(set.intersection(*[set(items[k].get(field,{}))for k in scope]))
    return {metric:sum(items[k][field][metric]*wt for k,wt in scope.items())for metric in keys}


def _primary(source,group,name,parents):
    layout=WGT[group];missing=[k for k in layout if k not in source or name not in source[k]['series']]
    if missing:return dict(available=False,reason='missing parent-complete unit/contrast',units_missing=missing,
                          technical_valid=False,robust=False,stable_numeric=False,mean=None,ordinary=[None,None],adjusted=[None,None])
    units=tuple(layout)
    flags={k:bool(source[k]['technical']and (source[k]['closed']if name.startswith('H_')else True))for k in units}
    xs={k:source[k]['series'][name]for k in units}
    avg=sum(xs[k]*v for k,v in layout.items())
    if group=='X':
        r=external(*(source[a]['series']for a in units))
        require(np.max(abs(r[name]-avg))<=1.e-10,'external weights')
    stat=summarize(avg,technical=all(flags.values()))
    ref=[source[k]['scope'].get(name)for k in units if source[k]['scope'].get(name)is not None]
    limits=dict(floor_limited=bool(ref and all(k['floor_limited']for k in ref)),
                ceiling_limited=bool(ref and all(k['ceiling_limited']for k in ref)))
    # Only diagnostic leave-one-model sensitivity renormalizes the remaining weights.
    # This does not define a new primary statistic and is never used to fill missing data.
    leave={}
    for tag in sorted({x.split('_')[0] for x in layout}):
        keep=[k for k in layout if k.split('_')[0]!=tag]
        if keep:
            v=sum(xs[k]*layout[k]for k in keep)/sum(layout[k]for k in keep)
            leave[tag]=float(v.mean())
    stat.update(available=True,population=group,metric=name,weight=layout,drop_model_descriptive=leave,
                max_parent=parents[stat['top_idx']],by_parent=_aslist(avg),
                components={k:dict(mean=float(x.mean()),weight=layout[k],technical_valid=flags[k],
                     dev2_dev1=[float(x[:24].mean()),float(x[24:].mean())],by_parent=_aslist(x),**_signed(x))
                   for k,x in xs.items()},**limits)
    return stat


def _combine_flags(units,uni,panel,primary,data):
    s={}
    def pooled(group,d,name,require_controls=False):
        w=WGT[group]
        if not all(k in d and d[k]['technical'] and name in d[k]['series']and
                   (not require_controls or d[k].get('controls',False))for k in w):return None
        return sum(w[k]*d[k]['series'][name]for k in w)
    def mean(group,d,name):
        a=pooled(group,d,name)
        return None if a is None else float(a.mean())
    x=pooled('G',uni,'gain12_IP');s['gain12_ok']=None if x is None else bool(x.mean()>0 and x[:24].mean()>0 and x[24:].mean()>0)
    s['gain12']=[float(x.mean()),float(x[:24].mean()),float(x[24:].mean())]if x is not None else None
    signs={t:float(uni[t]['series']['I_IP'].mean())for t in G if t in uni and uni[t]['technical'] and 'I_IP'in uni[t]['series']}
    s['local_by_unit']=signs
    s['three_local']=(sum(v>0 for v in signs.values())>=3)if len(signs)==4 else None
    s['closed_BE']=True if all(t in uni and uni[t]['closed']for t in BE)else None
    for m in METH:
        s['closer_'+m]=mean('BE',uni,'proximity_'+m) if s['closed_BE'] else None
    s['Q_H_positive95']=None
    s['Q_H_ordinary']={}
    if 'Q_rot'in uni and uni['Q_rot']['closed']:
        for m in METH:
            t=uni['Q_rot']['series']['H_'+m]
            interval=np.quantile(t[_draws()].mean(1),[.025,.975]).tolist()
            s['Q_H_ordinary'][m]=dict(mean=float(t.mean()),ordinary=interval)
        s['Q_H_positive95']=all(u['mean']>0 and u['ordinary'][0]>0 for u in s['Q_H_ordinary'].values())
    s['controls']={};s['vs_neg']={};s['vs_AVG1']={}
    for group in ('G','Qr','Gr','Qx'):
        s['controls'][group]=True if all(t in panel and panel[t].get('controls')for t in POOLS[group])else None
        s['vs_neg'][group]=mean(group,panel,'vs_neg')if s['controls'][group]else None
        s['vs_AVG1'][group]=mean(group,panel,'vs_AVG1')
    s['coverage']={k:panel.get(k,{}).get('n_reverse')for k in POOLS['X']}
    coverage=list(s['coverage'].values())
    lower=sum(n is not None and n>0 for n in coverage);upper=lower+sum(n is None for n in coverage)
    s['reversed_in_two']=True if lower>=2 else False if upper<2 else None
    s['chosen_X']=mean('X',panel,'chosen_minus_mean')
    for g in ('Qr','Gr','Qx'):
        s[g+'_TR']=mean(g,panel,'T_R')
        s[g+'_TP']=mean(g,panel,'T_P')
    s['boundary_confirmed']=bool(data.get('boundary_confirmed',False))
    return s


def _primary_stats(units,uni,panel,parents,data):
    primary={}
    for idx,(group,k)in NAMES.items():
        z=_primary(uni if int(idx)<5 else panel,group,k,parents)
        z['population']=group;z['metric']=k;z['number']=int(idx)
        if int(idx)>=11:
            q={n:panel.get(n,{}).get('n_reverse')for n in POOLS['X']}
            z['pair_coverage']=q;z['identified']=bool(z['available']and any(v for v in q.values()))
        primary[idx]=z
    sig=_combine_flags(units,uni,panel,primary,data)
    return primary,decision(primary,sig)


def _detail(algs,descriptive_ci):
    # Report actions separately for each fixed population; missing controls are not imputed.
    summaries=[];parent=[];series={}
    for group,member in WGT.items():
        combined=_mixed(member,algs,'series')
        if combined:
            valid=all(algs[k]['technical']for k in member)
            # A pooled H is not identified if even one required endpoint is unclosed.
            for name,x in combined.items():
                ok=valid and all(algs[k].get('closed',False)for k in member)if name.startswith(('H_','I_gap_','alpha_','content_','proximity_','nonadd_'))else valid
                series[(group,name)]=x
                parent.append(dict(population=group,metric=name,technical_valid=ok,values=_aslist(x)))
    for label,item in algs.items():
        for key,x in item['series'].items():
            series[(label,key)]=x
            ok=item['technical']and item.get('closed',False)if key.startswith(('H_','I_gap_','alpha_','content_','proximity_','nonadd_'))else item['technical']
            parent.append(dict(population=label,metric=key,technical_valid=ok,values=_aslist(x)))
    if not parent:return [],[]
    technical={(k['population'],k['metric']):k['technical_valid']for k in parent}
    summary=_descriptors(series,allci=descriptive_ci)
    for sample,rows in summary.items():
        for (name,key),z in rows.items():
            lo,hi=z.pop('ordinary')if z['ordinary']is not None else (None,None)
            z.pop('ordinary',None)
            summaries.append(dict(population=name,metric=key,sample=sample,technical_valid=technical[name,key],
                    lo=lo,hi=hi,**z))
    return summaries,parent


def _unit_coverage(u,token,uniform,panels):
    rows={}
    basic,extra=_verify_arms(token,u,'uniform',uniform)
    rows['uniform']=dict(critical=basic,other=extra,status=uniform['status'],limits=uniform['scope'])
    for panel in PANELS:
        p=panels[panel][token]
        basic,extra=_verify_arms(token,u,panel,p)
        rows[panel]=dict(critical=basic,other=extra,controls=p['controls'],technical_valid=p['technical'],
                 source=p['source'],limits=p['scope'],reason=p.get('reason'))
    return rows


def _output_folder(out):
    p=Path(out).absolute()
    require(p!=ROOT and p.is_relative_to(ROOT) and p.resolve(strict=False)==p,'output must lie beneath the R11 run')
    for q in [p]+list(p.parents):
        if q==ROOT:break
        require(not q.is_symlink(),'no output links')
    p.mkdir(parents=True,exist_ok=False)
    return p


def _json(obj):
    if isinstance(obj,(int,np.integer)):return int(obj)
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.bool_):return bool(obj)
    if isinstance(obj,np.floating):return float(obj)
    raise TypeError(type(obj).__name__)


def _text(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':'),default=_json)


def _save_json(p,obj):
    with p.open('x',encoding='utf8')as f:f.write(_text(obj)+'\n')


def _csv(p,rows):
    rows=list(rows)
    if not rows:return
    with p.open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        for r in rows:w.writerow({k:_text(v)if isinstance(v,(dict,list,tuple))else v for k,v in r.items()})


def _tables(out):
    primary=out['primary'];parents=out['parents']
    main=[];pr=[];L=[];model=[];samples=[]
    for k,z in primary.items():
        r=dict(number=int(k),population=z['population'],metric=z['metric'],available=z['available'],technical_valid=z['technical_valid'],robust=z['robust'])
        if not z['available']:
            main.append(dict(**r,reason=z['reason'],units_missing=z['units_missing']));continue
        main.append(dict(**r,mean=z['mean'],lo=z['ordinary'][0],hi=z['ordinary'][1],lower=z['adjusted'][0],upper=z['adjusted'][1],
               strat_lo=z['stratified_ordinary'][0],strat_hi=z['stratified_ordinary'][1],strat_lower=z['stratified_adjusted'][0],strat_upper=z['stratified_adjusted'][1],
               nz=z['n_nonzero'],positive=z['wins'],negative=z['losses'],ties=z['ties'],min_loo=z['min_loo'],max_loo=z['max_loo'],
               dev2=z['dev2_dev1'][0],dev1=z['dev2_dev1'][1],peak_parent=z['max_parent'],peak_value=z['top_value'],
               peak_absolute_share=z['top_abs_share'],flip_p=z['signflip']['p'],flip_n=z['signflip']['n_draws'],
               fragile=z['fragile'],floor=z['floor_limited'],ceiling=z['ceiling_limited'],coverage=z.get('pair_coverage')))
        for q,b in z['batches'].items():
            samples.append(dict(**r,batch=q,mean=b['mean'],lo=b['ordinary'][0],hi=b['ordinary'][1],lower=b['adjusted'][0],upper=b['adjusted'][1],
                        nz=b['n_nonzero'],positive=b['wins'],negative=b['losses'],ties=b['ties'],flip_p=b['signflip']['p']))
        for j,v in enumerate(z['by_parent']):
            pr.append(dict(**r,j=j,parent=parents[j],split='DEV2'if j<24 else'DEV1',value=v,
               **{name:n['by_parent'][j]for name,n in z['components'].items()}))
            L.append(dict(**r,j=j,parent=parents[j],leave_value=z['loo'][j]))
        for t,v in z['drop_model_descriptive'].items():model.append(dict(**r,dropped=t,leave_value=v))
    result=dict(primary=main,primary_by_parent=pr,primary_split=samples,leave_parent=L,leave_model=model)
    info=[];grp=[];modelcases=[];placement=[];perpred=[]
    for panel,units in out['panels'].items():
        for name,u in units.items():
            common=dict(panel=panel,unit=name,source=u['source'])
            for g in u['groups']:
                grp.append(dict(**common,group=g['group'],i=g['i'],R_hat=g['R_hat'],P_hat=g['P_hat'],**g['means']))
            for m,w in u['methods'].items():
                for sample,stats in w['rank'].items():
                    for metric,values in stats.items():
                        info.append(dict(**common,method=m,sample=sample,metric=metric,
                              hi=w['rhi'if metric=='R'else'phi'],lo=w['rlo'if metric=='R'else'plo'],same_low=w['same_low_as_main'],**values))
                for i in range(len(w['R'])):
                    perpred.append(dict(**common,method=m,group=i,R=w['R'][i],P=w['P'][i]))
            for z in u['reverse_pairs']:modelcases.append(dict(**common,**z))
            for z in u['pairs']:placement.append(dict(**common,**z))
    result.update(prediction_summary=info,group_scores=grp,reverse_pairs=modelcases,layout_dispersion=placement,forecasts=perpred)
    return result


def _report(out,dest):
    p=_output_folder(dest)
    _save_json(p/'results.json',out)
    _save_json(p/'decision.json',{k:out[k]for k in ('verdict','flags','gate_details','routes','signals','blind_inference','seed','draws','family')})
    _save_json(p/'paired.json',out['contrasts'])
    _save_json(p/'coverage.json',out['coverage'])
    _save_json(p/'single_checks.json',out['replay'])
    for k,v in _tables(out).items():_csv(p/(k+'.csv'),v)
    for k,v in out['details'].items():_csv(p/(k+'.csv'),v)
    _csv(p/'single_checks.csv',out['replay']['checks'])
    _csv(p/'single_triggers.csv',out['replay']['events'])
    _csv(p/'levels.csv',out['levels'])


def run(data,dest=None,*,descriptive_ci=True):
    """Return full paired statistics with one fixed decision. Inputs must already be scored.
    All parent arrays are assigned by physical document, never by observed performance.
    """
    parents,units=_read_units(data)
    audit=triggers(data)
    uniforms={k:_uniform(v,k)for k,v in units.items()}
    panels={n:{k:_panel(v,k,n)for k,v in units.items()}for n in PANELS}
    missing=set(UNITS)-set(units)
    unresolved=[]
    for unit,panel in audit['expand']:
        if panels[panel][unit]['source']!='single':
            panels[panel][unit]['technical']=False
            unresolved.append([unit,panel])
    coverage={k:_unit_coverage(v,k,uniforms[k],panels)for k,v in units.items()}
    for key,metrics in coverage.items():
        if metrics['uniform']['critical']:uniforms[key]['technical']=False
        for panel in PANELS:
            if metrics[panel]['critical']:panels[panel][key]['technical']=False
    primary,dec=_primary_stats(units,uniforms,panels['A150'],parents,data)
    batch_views={name:dict(v,override=False)for name,v in units.items()}
    other={}
    if any(p['source']=='single'for u in panels.values()for p in u.values()):
        for panel in PANELS:
            other[panel]={k:_panel(v,k,panel)for k,v in batch_views.items()}
    summaries={};contrasts={}
    for name,table in [('uniform',uniforms),*panels.items(),*[('retained_batch_'+p,rows)for p,rows in other.items()]]:
        summaries[name],contrasts[name]=_detail(table,descriptive_ci)
    levels=[]
    for token,u in units.items():
        for source in ('U','single'):
            for a,vec in u[source].items():
                for k,v in vec.items():
                    for sample,sl in SLICES.items():
                        x=v[sl]
                        if not np.isfinite(x).all():continue
                        levels.append(dict(unit=token,source='batch'if source=='U'else'single',table=source,layout=a,rule=k,sample=sample,n=len(x),
                          mean=float(x.mean()),sd=float(x.std(ddof=1)),floor=int((x<=5).sum()),ceiling=int((x>=95).sum())))
    panel_report={n:{k:{a:b for a,b in v.items()if a!='series'}for k,v in tbl.items()}for n,tbl in panels.items()}
    output=dict(**dec,primary=primary,parents=parents,input_sha=hashlib.sha256(_text(data).encode()).hexdigest(),
        details=summaries,contrasts=contrasts,panels=panel_report,levels=levels,coverage=coverage,
        missing_units=sorted(missing),replay={**audit,'unresolved':unresolved},descriptive_ci=descriptive_ci)
    if dest is not None:_report(output,dest)
    return output
