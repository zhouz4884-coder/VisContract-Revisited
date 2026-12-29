"""R11 amendment v2 §§4.1–4.5. Additional descriptive checks only.

No model, task labels, candidate search, data discovery or main decision calls.
The formal entry accepts the frozen choices and the original, scored effective endpoint
table, verifies their linkage, and never selects between the two primary estimators.
"""
from __future__ import annotations
import csv
from datetime import datetime,timezone
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np

V2=Path(__file__).resolve().parent
RUN=V2.parent.parent
READER=RUN.parents[1]/'R10'/'allow10.json'
GOAL_SHA='7cadcf12cb626099c14853409dfc1203fef4749c277adba753b8393a963c1b90'
HELPER_SHA='3b9772a610340d95528a4ded162a035580c97ea20486370cd72b5ecec1fdca01'
EPS=1.e-10
SEED=6122911
REPS=50000
N=48
GROUPS={'B':[[4],[9],[14]],'E':[[5],[11],[17],[23]],'N':[[4],[9],[14],[19]],
        'M':[[4],[9],[14],[19]],'Q':[list(range(i,i+4))for i in range(0,28,4)]}
POPS={'G':{t+'_rot':1/4 for t in 'BENM'},'Qr':{'Q_rot':1.},
      'Gr':{'B_rtn':.5,'M_rtn':.5},'Qx':{'Q_rtn':1.},
      'X':{'Q_rot':1/3,'B_rtn':1/6,'M_rtn':1/6,'Q_rtn':1/3}}
CELLS=tuple(POPS['G'])+tuple(POPS['X'])
PANELS=('A150','A22')
SL={'DEV':slice(None),'DEV2':slice(0,24),'DEV1':slice(24,48)}
METHODS=('F','D')
STATUS='ADDED_DESCRIPTIVE'
GROWTH='POSTHOC_HYBRID'
def need(x,*msg):
    if not x:raise ValueError(msg)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def readfile(path):
    p=Path(path)
    need(p.resolve(strict=True)==p and p.is_file(),'unexpected link or missing file',p)
    return p.read_bytes()
need(sha(readfile(V2/'choice_check.py'))==HELPER_SHA,'choice_check digest')
sys.path.insert(0,str(V2))
import choice_check as cc
need(Path(cc.__file__).resolve()==V2/'choice_check.py'and cc.EPS==EPS,'helper identity')
sys.path.pop(0)

def _json(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return v.as_posix()
    raise TypeError(type(v))
def text(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,sort_keys=True,default=_json,separators=(',',':'))
def now():return datetime.now(timezone.utc).isoformat()
def close(a,b,atol=EPS):
    np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=0,atol=atol)
def vector(data,n):
    a=np.asarray(data,dtype=float)
    need(a.shape==(n,)and np.isfinite(a).all(),'incomplete or nonfinite vector',n,a.shape)
    return a
def sign(x):
    y=np.asarray(x)
    if y.ndim==0:return 1 if y>EPS else -1 if y< -EPS else 0
    return np.where(y>EPS,1,np.where(y< -EPS,-1,0))
def choose(v):
    z=np.asarray(v);a=(z-z.min()<=EPS).astype(float)
    return a/a.sum()
def chosen(ids,w):return [i for i,a in zip(ids,w)if a>0]
def same(x,y):return bool(np.array_equal(np.asarray(x),np.asarray(y)))
def emit(root,name,rows):
    rows=list(rows);need(rows,'empty table',name)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (root/name).open('x',encoding='utf-8-sig',newline='')as f:
        sink=csv.DictWriter(f,fieldnames=fields)
        sink.writeheader()
        for r in rows:
            sink.writerow({k:text(v) if isinstance(v,(dict,list,tuple,np.ndarray))else v for k,v in r.items()})
def extremes(ids,a):
    return chosen(ids,choose(a)),chosen(ids,choose(-a))
def interval_radius(z,q):
    return max(0.,z-q),min(100.,z+q)

@lru_cache(None)
def draws(n):
    need(n in (24,48),'parent count')
    a=np.random.default_rng(SEED).integers(0,n,(REPS,n));a.flags.writeable=False
    return a
@lru_cache(None)
def boot_weights(n):
    a=draws(n)
    w=np.bincount((np.arange(REPS)[:,None]*n+a).ravel(),minlength=REPS*n).reshape(REPS,n)/n
    w.flags.writeable=False
    return w
def summaries(rows):
    """Attach one ordinary CI for each descriptive paired contrast, with synchronized IDs."""
    if not rows:return []
    out=[]
    for sample,sl in SL.items():
        for start in range(0,len(rows),64):
            block=rows[start:start+64]
            x=np.stack([vector(vals,N)[sl]for tags,vals in block],axis=1)
            n=x.shape[0]
            point=x.mean(0)
            low=point.copy();high=point.copy()
            j=np.where(np.ptp(x,axis=0)>0)[0]
            if len(j):
                rep=boot_weights(n)@x[:,j]
                low[j],high[j]=np.quantile(rep,[.025,.975],axis=0)
            for i,(tags,_)in enumerate(block):
                y=x[:,i]
                row=dict(sample=sample,n=n,mean=float(point[i]),lo95=float(low[i]),hi95=float(high[i]),
                         wins=int((y>EPS).sum()),losses=int((y< -EPS).sum()),ties=int((abs(y)<=EPS).sum()),
                         nonzero=int((abs(y)>EPS).sum()),mean_abs=float(abs(y).mean()),
                         pos_contribution=float(np.maximum(y,0).mean()),neg_contribution=float(np.minimum(y,0).mean()))
                out.append({**tags,**row})
    return out

def verify_sources(data,choices,approved):
    """Demand the exact parent and group order. Do not search for alternative records."""
    seq=[x['parent']for x in approved['dev']]
    need(len(seq)==len(set(seq))==N and all(isinstance(k,str)and k for k in seq),'invalid allowlist')
    need(data['parents']==seq,'scored parent shift')
    need(all(j==r['j']and r['group']==('DEV2'if j<24 else'DEV1')for j,r in enumerate(approved['dev'])),'group order')
    need(set(data['units'])==set(choices['cells'])==set(CELLS),'incomplete condition set')
    for cell in CELLS:
        u=data['units'][cell];z=choices['cells'][cell]
        groups=GROUPS[cell[0]]
        need(u['groups']==z['groups']==groups and u.get('parents',seq)==seq,'physical group mismatch',cell)
        need(u['tag']==cell.split('_')[0]and u['codec']==cell.split('_')[1],'unit name',cell)
        ids=['+'.join(map(str,g))for g in groups]
        need(z['ids']==ids and len(ids)==len(set(ids)),'group ids',cell)
        for panel in PANELS:
            for key in ('valid','controls'):
                ok=u[key];ok=ok.get(panel,False)if isinstance(ok,dict)else ok
                need(ok is True,'unresolved use of a main panel',cell,panel,key)
            need(type(u['override'][panel])is bool,'kernel resolution',cell,panel)
            high=u['layouts'][panel+'_H']
            costs=[]
            for j,gp in enumerate(groups):
                lab=panel+'_K'+str(j)
                v=[q[:]for q in high]
                for s in gp:
                    need(v[s][0]==2,'high reference',cell,panel,s)
                    v[s][0]=1
                need(v==u['layouts'][lab],'low layout order',cell,panel,lab)
                costs.append(vector(u['bytes'][lab],48))
            paid=np.stack(costs)
            need(np.equal(paid,paid[0]).all()and (paid>0).all()and (np.rint(paid)==paid).all(),'billing issue',cell,panel)
            need((vector(u['bytes'][panel+'_H'],48)>paid[0]).all(),'high fee',cell,panel)
    return seq

def aligned(u,panel):
    stem='single' if u['override'][panel]else'U'
    bank=u[stem]
    labels=[panel+'_K'+str(j)for j in range(len(u['groups']))]
    def mat(rule):
        x=np.stack([vector(bank[n][rule],N)for n in labels])
        need(x.min()>=0 and x.max()<=100,'U outside [0,100]')
        return x
    high=vector(bank[panel+'_H']['0'],N)
    close(high,vector(bank[panel+'_H']['C'],N))
    return mat('0'),mat('C'),high,'single'if stem=='single'else'batch',labels

def verified_choice(row,u,panel,method):
    n=len(u['groups'])
    b=vector(row['p0'],n);c=vector(row['pc'],n)
    w=vector(row['w0'],n);v=vector(row['wc'],n)
    close(w,choose(b));close(v,choose(c))
    r=vector(row.get('r',b-c),n)
    close(b-c,r)
    if method in ('F','D','reader','prior'):
        s=u['pred'][panel][{'F':'main','D':'kl'}.get(method,method)]
        close(s['P'],c)
        close(s['R'],r)
    if method in METHODS:
        for a,k in [(b,'gap0'),(c,'gapc')]:
            if row.get(k)is not None:close(np.diff(np.sort(a)[:2])[0],row[k])
    o=np.argwhere(((r[:,None]-r)>EPS)&((c-c[:,None])>EPS))
    f=np.argwhere(((b[:,None]-b)>EPS)&((c-c[:,None])>EPS))
    if method in METHODS:
        for k,arr in [('opposite',o),('strict_pairs',f)]:
            old=np.asarray(row[k],int).reshape(-1,2)
            need(sorted(map(tuple,old))==sorted(map(tuple,arr)),method,k,'pair identity')
    return dict(p0=b,pc=c,r=r,w0=w,wc=v,opposite=o,strict_pairs=f)
def paired_fields(check,raw,cal):
    a,b=check['w0'],check['wc']
    result={'U0_w0':a@raw,'U0_wc':b@raw,'UC_w0':a@cal,'UC_wc':b@cal}
    result.update(total=result['UC_wc']-result['U0_w0'],fixed=check['fixed'],G_move=check['move'],
                  G_before=check['before'],R_change=check['change'],vs_mean=check['vs_mean'])
    close(result['total'],result['fixed']+result['G_move'])
    close(result['G_move']-result['G_before'],result['R_change'])
    return result

def menu_rows(base,ids,c,raw,cal,q,lock):
    """Only static means define winners. No winner is picked on an individual page."""
    out=[]
    for sample,sl in SL.items():
        a=raw[:,sl];b=cal[:,sl];x=a.mean(1);y=b.mean(1)
        m=cc.menu_stats(a,b,c['p0'],c['pc'],c['w0'],c['wc'],c['move'][sl])
        t0,t1=extremes(ids,x);s0,s1=extremes(ids,y)
        i,j=np.triu_indices(len(x),1)
        gap_a=abs(a[i]-a[j]).mean(0);gap_b=abs(b[i]-b[j]).mean(0)
        row=dict(**base,sample=sample,n=a.shape[1],menu='K_lows_only',n_groups=len(x),
             group_ids=ids,raw_min=x.min(),raw_max=x.max(),cal_min=y.min(),cal_max=y.max(),
             raw_worst=t0,raw_best=t1,cal_worst=s0,cal_best=s1,
             static_old_worst_change=choose(x)@(y-x),static_old_best_change=choose(-x)@(y-x),
             mean_page_abs_gap_raw=gap_a.mean(),mean_page_abs_gap_cal=gap_b.mean(),
             abs_gap_after_mean_raw=abs(x[i]-x[j]).mean(),abs_gap_after_mean_cal=abs(y[i]-y[j]).mean(),
             n_both_page_gap_zero=int(((gap_a<=EPS)&(gap_b<=EPS)).sum()),
             G_move=c['move'][sl].mean(),G_before=c['before'][sl].mean(),
             preference_flip=bool(c['before'][sl].mean()< -EPS and c['move'][sl].mean()>EPS),
             already_better=bool(c['before'][sl].mean()>EPS and c['move'][sl].mean()>EPS),
             mean_abs_move=abs(c['move'][sl]).mean(),switched_mass=c['switched_mass'],
             choice0=chosen(ids,c['w0']),choicec=chosen(ids,c['wc']),same_choice=same(c['w0'],c['wc']),
             w0=c['w0'],wc=c['wc'],p0=c['p0'],pc=c['pc'],gap0=lock.get('gap0'),gapc=lock.get('gapc'),
             stable0=lock.get('stable0'),stablec=lock.get('stablec'),uncertainty_scope='sample_only_not_deployable')
        for tag,arr in [('raw',a),('cal',b)]:
            for name,crit in [('floor5',arr<=5),('ceiling95',arr>=95),('zero',arr<=EPS),('perfect',arr>=100-EPS)]:
                row[tag+'_'+name]=int(crit.sum())
                row[tag+'_'+name+'_by_group']=crit.sum(1)
                row[tag+'_'+name+'_all_groups']=int(crit.all(0).sum())
        for key in ['raw_on_cal','cal_on_cal']:
            row.update({key+'_'+k:v for k,v in m.pop(key).items()})
        row.update(m)
        row['spread_change']=m['spread_cal']-m['spread_raw']
        if sample=='DEV':
            row['q95']=q
            for key in ['spread_raw','spread_cal','regret_w0_on_cal','regret_wc_on_cal']:
                row[key+'_lo'],row[key+'_hi']=interval_radius(m[key],q)
            row['spread_change_lo']=row['spread_change']-2*q
            row['spread_change_hi']=row['spread_change']+2*q
        out.append(row)
    for key in ['raw_best','cal_best','raw_worst','cal_worst']:
        out[0][key+'_batches_agree']=out[1][key]==out[2][key]
    return out

def pair_rows(base,c,ids,raw,cal,high,parents,rows,docs,scores):
    i0,j0=np.triu_indices(len(ids),1)
    for kind in ('opposite','strict_pairs'):
        pairs=c[kind];n=len(pairs)
        meta=dict(**base,pair_kind=kind,n_pairs=n,possible_pairs=len(i0),coverage=n/len(i0))
        if not n:
            for sample in SL:
                rows.append(dict(**meta,sample=sample,status='NO_OPPOSITE_ZERO'if kind=='opposite'else'NO_STRICT_UNIDENTIFIED',
                                 contribution=0 if kind=='opposite'else None))
            if kind=='opposite':
                for key in ['delta0','deltaC','minus_delta0','R_diff']:
                    scores[kind+'_'+key]=np.zeros(N)
            continue
        raw_gap=[];cal_gap=[]
        for ix,(i,j) in enumerate(pairs):
            d0=raw[i]-raw[j];dc=cal[i]-cal[j]
            close(dc-d0,(cal[i]-raw[i])-(cal[j]-raw[j]))
            close(dc,(high-cal[j])-(high-cal[i]))
            if kind=='strict_pairs':
                close(c['pre'][ix],-d0);close(c['post'][ix],dc)
            raw_gap.append(d0);cal_gap.append(dc)
            info=dict(**meta,i=int(i),j=int(j),group_i=ids[i],group_j=ids[j],
                      Rhat_i_minus_j=c['r'][i]-c['r'][j],PChat_j_minus_i=c['pc'][j]-c['pc'][i],
                      P0hat_i_minus_j=c['p0'][i]-c['p0'][j],group_weight=1/n)
            for k,parent in enumerate(parents):
                docs.append(dict(**info,parent=parent,index=k,sample='DEV2'if k<24 else'DEV1',delta0=d0[k],
                                 minus_delta0=-d0[k],deltaC=dc[k],R_diff=dc[k]-d0[k],P_diff=dc[k]))
            for rec in summaries([({'metric':k},y)for k,y in [('delta0',d0),('deltaC',dc),
                                              ('minus_delta0',-d0),('R_diff',dc-d0)]]):
                sl=SL[rec['sample']];u=d0[sl].mean();v=dc[sl].mean()
                both=bool(-u>EPS and v>EPS)
                rows.append(dict(**info,**rec,status='MEASURED',delta0=u,minus_delta0=-u,deltaC=v,R_diff=v-u,P_diff=v,
                            sign_pre=sign(-u),sign_post=sign(v),sign_R=sign(v-u),
                            abs_shared_term_larger=bool(abs(v)>abs(u)+EPS),
                            recovery_and_remaining_positive=bool(v-u>EPS and v>EPS),
                            both_pre_post_positive=both,counterexample=not both if kind=='strict_pairs'else None))
        d0=np.mean(raw_gap,axis=0);dc=np.mean(cal_gap,axis=0)
        for key,y in [('delta0',d0),('deltaC',dc),('minus_delta0',-d0),('R_diff',dc-d0)]:
            scores[kind+'_'+key]=y

def hybrid(base,locked,core,raw,cal,q,ids,parents,rows,scores):
    z=locked.get('mix',{});tags={**base,'analysis':GROWTH,'predictor':'mix'}
    if not z.get('available')or not all(k in core for k in METHODS):
        rows.append(dict(**tags,status='UNAVAILABLE',reason=z.get('reason','missing locked predictor')))
        return None
    d=core['D'];f=core['F']
    check=cc.hybrid_probe(d['p0'],z['e0'],z['ec'],z['energy'])
    need(check is not None,'undefined ratio for supposedly available mix')
    close(check['ratio'],z['rho']);close(check['risk'],z['pc']);close(z['p0'],d['p0'])
    e0=abs(d['p0']-d['pc']);em=abs(check['risk']-d['pc'])
    m=cc.supplement(z['p0'],z['pc'],raw,cal,ids=ids,parent_ids=parents)
    close(z['w0'],m['w0']);close(z['wc'],m['wc'])
    for i,g in enumerate(ids):
        p0=d['p0'][i];pc=d['pc'][i];rho=z['rho'][i]
        rows.append(dict(**tags,record='CAL_group',group=g,status='AVAILABLE',p0_D=p0,pc_F=f['pc'][i],pc_mix=z['pc'][i],
                    pc_D=pc,abs_err_D0=e0[i],abs_err_mix=em[i],error_reduction=e0[i]-em[i],
                    rho=rho,rho_gt_one=rho>1,max_ratio=rho==max(z['rho']),e0=z['e0'][i],ec=z['ec'][i],
                    energy=z['energy'][i],D0_sign=sign(p0),DC_sign=sign(pc),nonpositive_D0=p0<=EPS,
                    nonpositive_DC=pc<=EPS,strict_sign_counterexample=bool((p0>EPS and pc< -EPS)or(p0< -EPS and pc>EPS))))
    rows.append(dict(**tags,record='CAL_equal_group_mean',status='AVAILABLE',abs_err_D0=e0.mean(),
                abs_err_mix=em.mean(),error_reduction=e0.mean()-em.mean(),closer=bool(em.mean()<e0.mean()-EPS)))
    methods={'D0':(d['p0'],d['w0']),'F_C':(f['pc'],f['wc']),'mix':(check['risk'],m['wc']),'D_C':(d['pc'],d['wc'])}
    for name,(risk,w)in methods.items():
        scores['hybrid_UC_'+name]=w@cal
        for sample,sl in SL.items():
            y=cal[:,sl].mean(1);r=y.max()-w@y
            row={**tags,'predictor':name,'record':'DEV_choice','sample':sample,'status':'AVAILABLE',
                 'selected':chosen(ids,w),'risk':risk,'w':w,'mean_UC':w@y,'regret':r,**cc.pair_score(risk,y)}
            if sample=='DEV':row['regret_lo'],row['regret_hi']=interval_radius(r,q)
            for other,(_,v)in methods.items():
                row['same_'+other]=same(w,v);row['TV_'+other]=.5*abs(w-v).sum()
            rows.append(row)
    for k,l in itertools.combinations(methods,2):
        scores['hybrid_'+k+'_minus_'+l]=scores['hybrid_UC_'+k]-scores['hybrid_UC_'+l]
    close(scores['hybrid_D0_minus_mix'],-m['move'])
    return {k:v[1]for k,v in methods.items()}

def aggregate(series,weights):
    """No missing unit can be removed to increase the reported average."""
    out=[];missing=[]
    for panel in PANELS:
        for method in (*METHODS,'F_vs_D','menu','mix'):
            if method=='mix'and panel!='A150':continue
            subset={c:series.get((c,panel,method),{})for c in CELLS}
            keys=set().union(*(x.keys()for x in subset.values()))
            if method in METHODS:
                keys|={'vs_reader','vs_prior','strict_pairs_minus_delta0','strict_pairs_deltaC',
                       'strict_pairs_delta0','strict_pairs_R_diff','G_move','G_before','R_change','fixed','total'}
            if method=='mix':keys|={'hybrid_D0_minus_mix'}
            for pop,w in weights.items():
                tags=dict(panel=panel,predictor=method,unit=pop,analysis=GROWTH if method=='mix'else STATUS)
                for metric in sorted(keys):
                    item=dict(**tags,metric=metric)
                    absent=[c for c in w if metric not in subset[c]]
                    if absent:
                        reason='NO_STRICT_OR_MISSING'if metric.startswith('strict_pairs')else'UNAVAILABLE'
                        missing.extend(dict(**item,status=reason,missing_cells=absent,sample=sample,mean=None)
                                       for sample in SL)
                    else:
                        combined=sum(subset[c][metric]*a for c,a in w.items())
                        out.append((dict(**item,status='OK'),combined))
    return summaries(out)+missing

def switch_audit(series,decisions,weights):
    out=[]
    for panel in PANELS:
        for method in (*METHODS,'F_vs_D'):
            for pop,w in weights.items():
                keys=[(c,panel,method)for c in w]
                row=dict(panel=panel,predictor=method,unit=pop,analysis=STATUS,n_cells=len(keys))
                if not all(k in decisions for k in keys):
                    out.append(dict(**row,status='UNAVAILABLE'));continue
                d=[decisions[k]for k in keys]
                rates=np.asarray(list(w.values()))
                same_dec=np.array([same(a,b)for a,b in d])
                tv=np.array([.5*abs(a-b).sum()for a,b in d])
                metric='G_move'if method in METHODS else'UC_F_minus_D'
                v=np.array([series[k][metric].mean()for k in keys])
                close(v[same_dec],np.zeros(same_dec.sum()))
                signv=sign(v)
                flip=None
                if method in METHODS:
                    before=np.array([series[k]['G_before'].mean()for k in keys])
                    flip=int(((before< -EPS)&(v>EPS)).sum())
                pos=rates@np.maximum(v,0);neg=rates@np.minimum(v,0)
                out.append(dict(**row,status='OK',metric=metric,weighted_same=rates@same_dec,
                        n_same=int(same_dec.sum()),n_different=int((~same_dec).sum()),
                        n_different_zero=int(((~same_dec)&(signv==0)).sum()),n_different_positive=int((signv>0).sum()),
                        n_different_negative=int((signv<0).sum()),mean_abs_cell_gain=rates@abs(v),
                        n_choice_flip=flip,mass_tv=rates@tv,n_tied_first=sum(np.count_nonzero(a)>1 for a,b in d),
                        n_tied_second=sum(np.count_nonzero(b)>1 for a,b in d),weighted_pos=pos,weighted_neg=neg,
                        weighted_cancellation=min(pos,-neg),weighted_net=pos+neg,all_same_no_contrast=bool(same_dec.all())))
    return out

def hybrid_agreement(decisions,weights):
    out=[]
    for pop,w in weights.items():
        for a,b in itertools.combinations(('D0','F_C','mix','D_C'),2):
            row=dict(record='agreement',unit=pop,panel='A150',analysis=GROWTH,predictor=a,other=b)
            if not all(decisions.get(k)for k in w):
                out.append(dict(**row,status='UNAVAILABLE'));continue
            arr=np.array([same(decisions[k][a],decisions[k][b])for k in w])
            out.append(dict(**row,status='AVAILABLE',n_cells=len(w),n_same=int(arr.sum()),
                    agreement_rate=np.dot(arr,list(w.values())),all_same_no_contrast=bool(arr.all())))
    return out

def compute(data,choices,approved,inputs):
    parents=verify_sources(data,choices,approved)
    by_parent=[];menus=[];pairs=[];pair_docs=[];hyb=[];costs=[];missing=[]
    series={};decisions={};mix_decisions={}
    modelweights={**{c:{c:1.}for c in CELLS},**POPS}
    for cell in CELLS:
        u=data['units'][cell];entry=choices['cells'][cell];ids=entry['ids']
        for k in METHODS:
            cost=entry.get('cost',{}).get(k)
            costs.append(dict(unit=cell,predictor=k,analysis=STATUS,pages_source='CAL',status='OK'if cost else'UNAVAILABLE',
                              cost_scope='Geo_including_CPU_IO_not_common_BF_or_In'if k=='F'else'Full_all_arms_batches_with_BF_and_padding',
                              **(cost or {})))
        for method,scope in [('mean','uniform_over_all_K_lows'),('reader','static_reader_count'),('prior','historical_whole_source_risk')]:
            unavailable=method=='prior' and not entry['panels']['A150'][method].get('available')
            costs.append(dict(unit=cell,predictor=method,analysis=STATUS,cost_scope=scope,
                     pages_source='historical_CAL'if method=='prior'else'configuration_only',
                     status='UNAVAILABLE'if unavailable else'HISTORICAL_COST_NOT_TIMED'if method=='prior'else'ANALYTIC',
                     pages=None if method=='prior'else 0,forward_calls=None if method=='prior'else 0))
        for panel in PANELS:
            raw,cal,high,source,labels=aligned(u,panel)
            base=dict(model=u['tag'],codec=u['codec'],unit=cell,panel=panel,source=source,
                      analysis=STATUS,inputs_sha256=inputs)
            locked=entry['panels'][panel]
            q=cc.menu_radius(raw,cal,draws(N))
            i,j=np.triu_indices(len(raw),1)
            a=abs(raw[i]-raw[j]).mean(0);b=abs(cal[i]-cal[j]).mean(0)
            series[cell,panel,'menu']={'mean_pair_abs_raw':a,'mean_pair_abs_cal':b,'pair_gap_reduction':a-b}
            aux={}
            for method in (*METHODS,'reader','prior'):
                row=locked.get(method,{})
                if row.get('available'):
                    aux[method]=verified_choice(row,u,panel,method)
                else:
                    missing.append(dict(**base,predictor=method,reason=row.get('reason','NOT_IN_LOCK')))
            for method in METHODS:
                tags=dict(**base,predictor=method,group_order=ids)
                if method not in aux:
                    for k,parent in enumerate(parents):
                        by_parent.append(dict(**tags,parent=parent,index=k,reason=locked[method]['reason']))
                    continue
                z=aux[method]
                res=cc.supplement(z['p0'],z['pc'],raw,cal,ids=ids,parent_ids=parents)
                for key in ['w0','wc','strict_pairs']:close(res[key],z[key])
                z.update(res)
                tags.update(w0=z['w0'],wc=z['wc'],choice0=chosen(ids,z['w0']),choicec=chosen(ids,z['wc']),
                            switched_mass=z['switched_mass'],same_choice=same(z['w0'],z['wc']))
                decisions[cell,panel,method]=(z['w0'],z['wc'])
                values=paired_fields(z,raw,cal)
                values['UC_mean']=cal.mean(0)
                for alt in ('reader','prior'):
                    if alt in aux:
                        values['UC_'+alt]=aux[alt]['wc']@cal
                        values['vs_'+alt]=values['UC_wc']-values['UC_'+alt]
                        tags[alt+'_wc']=aux[alt]['wc']
                    else:tags[alt+'_missing']=locked.get(alt,{}).get('reason','NOT_IN_LOCK')
                if all(k in aux for k in METHODS):
                    values['UC_F_minus_D']=(aux['F']['wc']-aux['D']['wc'])@cal
                for k,parent in enumerate(parents):
                    by_parent.append(dict(**tags,parent=parent,index=k,split='DEV2'if k<24 else'DEV1',
                         U0=raw[:,k],UC=cal[:,k],UH=high[k],low_bytes=u['bytes'][labels[0]][k],
                         reason=None,**{name:float(arr[k])for name,arr in values.items()}))
                scores=series[cell,panel,method]={k:v for k,v in values.items()if k!='UC_F_minus_D'}
                pair_rows(dict(**base,predictor=method),z,ids,raw,cal,high,parents,pairs,pair_docs,scores)
                menus.extend(menu_rows(dict(**base,predictor=method),ids,z,raw,cal,q,locked[method]))
            if all(k in aux for k in METHODS):
                f,d=aux['F']['wc'],aux['D']['wc']
                decisions[cell,panel,'F_vs_D']=(d,f)
                series[cell,panel,'F_vs_D']={'UC_F_minus_D':(f-d)@cal}
            if panel=='A150':
                agg=series[cell,panel,'mix']={}
                mix_decisions[cell]=hybrid(base,locked,aux,raw,cal,q,ids,parents,hyb,agg)
    hyb.extend(hybrid_agreement(mix_decisions,modelweights))
    summary=aggregate(series,modelweights)
    switches=switch_audit(series,decisions,modelweights)
    return {'choice_by_parent.csv':by_parent,'pair_checks.csv':pairs,'menu_stats.csv':menus,
            'hybrid_probe.csv':hyb,'choicev2_pair_parents.csv':pair_docs,
            'choicev2_summary.csv':summary,'choicev2_switches.csv':switches,'choicev2_cost.csv':costs},missing

CHOICES_SHA='a9a53eddbce9acb8780439f16811c28b09ab7a9bc976b38b85a1f82cedf48518'
def prediction_inputs():
    """Read CAL-only artifacts and approved IDs. No DEV task records are needed."""
    raw=readfile(V2/'choices.lock.json');need(sha(raw)==CHOICES_SHA,'different choices lock')
    choices=json.loads(raw);need(choices['eps']==EPS,'tie rule')
    pins=choices['inputs']
    files={'amendment_01/v2/choices.lock.json':CHOICES_SHA}
    def get(key,path):
        blob=readfile(path);files[key]=sha(blob);need(files[key]==pins[key],'lock mismatch',key)
        return blob
    need(sha(get('amendment_01/v2/amendment.md',V2/'amendment.md'))==GOAL_SHA,'amendment changed')
    need(pins['amendment_01/v2/choice_check.py']==HELPER_SHA,'helper identity')
    files['amendment_01/v2/choice_check.py']=HELPER_SHA
    approved=json.loads(get('../../R10/allow10.json',READER))
    loc,full=[json.loads(get(key,RUN/key))for key in ['predictions.local.lock.json','predictions.full.lock.json']]
    probe=json.loads(get('amendment_01/v2/predv2_mix.lock.json',V2/'predv2_mix.lock.json'))
    need(probe['used_for_verdict']is False,'not exploratory')
    expected={}
    for cell in CELLS:
        entry=choices['cells'][cell];expected[cell]={}
        rows=entry['panels']['A150']['mix']
        for k,v in probe['cells'][cell].items():need(rows[k]==v,'unmatched CAL hybrid',cell,k)
        for panel in PANELS:
            pred={**loc['cells'][cell]['pred'][panel],**full['cells'][cell]['pred'][panel]}
            expected[cell][panel]=pred
            for m,name in [('F','main'),('D','kl'),('reader','reader'),('prior','prior')]:
                z=entry['panels'][panel][m]
                need(z['available']==(pred.get(name)is not None),'misreported availability',cell,panel,name)
                if z['available']:verified_choice(z,dict(groups=entry['groups'],pred=expected[cell]),panel,m)
    return approved,choices,expected,files

def run():
    start=now()
    # This entry point is called only by the original scoring operator after adjudication.
    verdict=readfile(RUN/'verdict.json')
    need(verdict==readfile(RUN/'analysis/main/decision.json'),'original verdict not independently finalized')
    decision=json.loads(verdict)
    need(decision['verdict']and decision['seed']==SEED and decision['draws']==REPS,'main protocol')
    approved,choices,expected,files=prediction_inputs()
    need(decision['prediction_lock']==files['predictions.full.lock.json'],'scored with other predictors')
    raw=readfile(RUN/'analysis/main/effective.json')
    need(sha(raw)==decision['effective_sha'],'different resolution')
    data=json.loads(raw);del raw
    need(data['scoring']['allow']==files['../../R10/allow10.json'],'allow mismatch')
    for cell in CELLS:
        need(data['units'][cell]['pred']==expected[cell],'predictors differ',cell)
    files.update({'analysis/main/effective.json':decision['effective_sha'],'verdict.json':sha(verdict),
                  'analysis/main/decision.json':sha(verdict),'amendment_01/v2/choicev2.py':sha(readfile(Path(__file__).resolve()))})
    receipt=readfile(V2/'choicev2_selftest.json')
    verified=json.loads(receipt)
    need(verified['status']=='PASS' and verified['script']==files['amendment_01/v2/choicev2.py']
          and verified['test']==sha(readfile(V2/'choicev2_test.py')),'unverified script')
    files['amendment_01/v2/choicev2_selftest.json']=sha(receipt)
    inputs=sha(text(files).encode('utf8'))
    tables,missing=compute(data,choices,approved,inputs)
    head='choicev2_summary.json'
    need(not any((V2/name).exists()for name in (*tables,head)),'existing additional output, do not overwrite')
    outputs={}
    for name,rows in tables.items():
        if name=='choicev2_pair_parents.csv'and not rows:rows=[dict(status='NO_PAIRS')]
        emit(V2,name,rows)
        outputs[name]={'rows':len(rows),'sha256':sha(readfile(V2/name))}
    result=dict(started_utc=start,completed_utc=now(),analysis=STATUS,used_for_verdict=False,verdict=decision['verdict'],
        files=files,inputs_sha256=inputs,outputs=outputs,missing=missing,eps=EPS,seed=SEED,reps=REPS,
        parent_resampling='PCG64 default_rng, paired 48 parent percentile intervals, common indices across all cells. Batches are descriptive.',
        paired_draws_sha256=sha(draws(48).astype('<i8').tobytes()),weights=POPS,
        kernel_override={cell:data['units'][cell]['override']for cell in CELLS},
        old_source='analysis/main/effective.json -> units[unit].U retained alongside single. override[panel] selects the complete matching kernel.',
        cost_note=choices['cost_note']+' Prior costs unavailable. Uniform selection and reader counting have no marginal CAL forward.',hybrid_scope='POSTHOC_HYBRID. Frozen CAL D0 and changed-group energy ratio only. D_C evaluates, never selects mix.',
        menu_scope='静态样本极值与后悔仅描述当前菜单。两批赢家改变或误差带宽时不确定。A22 仅为降 K 辅助面板。',
        pair_scope='原反序无组对时按零贡献汇总。严格翻转无组对时记缺失。两个批次分别检验方向，不能按组对数推断。abs_shared_term_larger 仅比较两项绝对大小。',
        switch_scope='相同选择计零。相异且均值位于数值零带内单列。正负贡献分别列出，不另定效应阈值。F_vs_D 初始列为 D，第二列为 F。',
        hybrid_agreement=[r for r in tables['hybrid_probe.csv']if r.get('record')=='agreement'],
        switches=tables['choicev2_switches.csv'],statics=[r for r in tables['menu_stats.csv']if r['sample']=='DEV'],
        aggregates=[r for r in tables['choicev2_summary.csv']if r['unit']in POPS])
    with (V2/head).open('x',encoding='utf8')as f:f.write(text(result)+'\n')
    print(text(dict(analysis=STATUS,verdict=decision['verdict'],outputs=outputs,summary_sha256=sha(readfile(V2/head)))))
    return result
if __name__=='__main__':run()
