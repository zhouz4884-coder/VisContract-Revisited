"""Independent public recomputation for R15's 96-parent paired outcomes.
Reads anonymized CSV and preregistered calibration choices only.
No question strings, private answers, scorer or torch are needed.
"""
from __future__ import annotations
from pathlib import Path
from statistics import fmean, median
import argparse, csv, hashlib, json, math, sys
import numpy as np

DIR=Path(__file__).resolve().parent
PUB=DIR/'public'
ACTIONS=dict(E='BF GL GG unit_GL unit_GG'.split(),
             Q='BF raw half full unit_raw unit_half unit_full equal head dKN'.split())
COLUMNS='U first second soft soft1 soft2 both exact1 exact2 cut1 cut2 same1 KL1'.split()
EXCLUDED={2,8,13,28,55,75,76,78,90}
MAIN=['E_fixed_GG_minus_selected','Q_RV_minus_R']


def require(term,where):
    if not term:
        raise ValueError('verification mismatch at '+where)


def H(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def loaded(p):
    return json.loads(p.read_text(encoding='utf8'))


def same(x,y,where='root'):
    if type(y)==dict:
        require(type(x)==dict and set(y)==set(x),where+' keys')
        for k in y:
            same(x[k],y[k],where+'.'+str(k))
    elif type(y)==list:
        require(type(x)==list and len(x)==len(y),where+' length')
        for j,(a,b) in enumerate(zip(x,y)):
            same(a,b,where+str(j))
    elif type(y)==bool:
        require(type(x)==bool and x==y,where)
    elif isinstance(y,(int,float,np.floating,np.integer)):
        require(type(x) in (int,float) and math.isclose(float(x),float(y),rel_tol=1.e-10,abs_tol=1.e-10),where)
    else:
        require(x==y,where)


def splits(x):
    return dict(mean=fmean(x),first48=fmean(x[:48]),last48=fmean(x[48:]),
                located87=fmean(v for j,v in enumerate(x)if j not in EXCLUDED))


def stats(x):
    means={k:fmean(r) for k,r in zip(COLUMNS,x.T)}
    scores=x[:,0]
    drop=scores.tolist()
    drop.remove(max(drop))
    means['n']=96
    z={'by_metric':means,'U':splits(scores),'drop_best':fmean(drop),
       'wins':sum(v>1.e-9 for v in scores),'losses':sum(v< -1.e-9 for v in scores),
       'positive_U':math.fsum(v for v in scores if v>0),'negative_U':math.fsum(v for v in scores if v<0),
       'median_delta_U':median(scores),'median_delta_KL1':median(x[:,-1]),
       'first_better':int(np.count_nonzero(x[:,1]>1.e-9)),
       'first_worse':int(np.count_nonzero(x[:,1]<-1.e-9))}
    z['ties']=96-z['wins']-z['losses']
    for name,col in [('both',6),('first',7),('second',8)]:
        z[name+'_fixed_sum']=math.fsum(v for v in x[:,col] if v>0)
        z[name+'_lost_sum']=math.fsum(-v for v in x[:,col] if v<0)
    return z


def collect(rows):
    banks={m:{k:np.zeros((96,len(COLUMNS)),dtype=float)for k in ACTIONS[m]}for m in ACTIONS}
    checks=set()
    for row in rows:
        m,j,a=row['model'],int(row['j']),row['arm']
        require(m in ACTIONS and a in ACTIONS[m] and 0<=j<96 and (m,j,a)not in checks,'coverage')
        checks.add((m,j,a))
        y=banks[m][a][j]
        for i,k in enumerate(COLUMNS):
            y[i]=float(row[k])
        require(np.isfinite(y).all() and y[-1]>=-1.e-5,'numbers')
        require(all(0<=v<=100 for v in y[:6]) and set(y[6:12])<= {0.,1.},'range')
        require(y[0]==min(y[1:3]) and y[3]==min(y[4:6]),'paired scores')
        for t in (1,2):
            require(y[t]==(y[t+3] if y[t+3]>50 else 0.) and y[6+t]==(y[t]==100),'ANLS')
        require(y[6]==(y[0]==100),'both')
    require(len(checks)==96*sum(len(v) for v in ACTIONS.values()),'count')
    for m,actions in banks.items():
        require((actions['BF'][:,11]==1).all() and (np.abs(actions['BF'][:,12])<1.e-5).all(),'BF identity')
        for arm in actions.values():
            require((arm[arm[:,11]==1,1]==actions['BF'][arm[:,11]==1,1]).all(),'first generation identity')
    return banks


def paired(E,Q,choices):
    def where(m,bg,k):
        return (E if m=='E'else Q)[('unit_'if bg=='unit'else '') + choices[m][bg][k]]
    p=E['GG']-where('E','actual','joint')
    qr=sum(where('Q',bg,'R') for bg in ('actual','unit'))/2
    qj=sum(where('Q',bg,'RV') for bg in ('actual','unit'))/2
    q=qj-qr
    extra={}
    for bg in ['actual','unit']:
        f='' if bg=='actual' else 'unit_'
        extra['E_'+bg+'_GG_minus_GL']=E[f+'GG']-E[f+'GL']
        for k in choices['E'][bg]:
            extra['E_'+bg+'_GG_minus_'+k]=E[f+'GG']-where('E',bg,k)
        extra['Q_'+bg+'_RV_minus_R']=where('Q',bg,'RV')-where('Q',bg,'R')
        for k in choices['Q'][bg]:
            for a in ('raw','half','full'):
                extra['Q_'+bg+'_'+k+'_minus_'+a]=where('Q',bg,k)-Q[f+a]
        for a,b in [('half','raw'),('full','half'),('full','raw')]:
            extra['Q_'+bg+'_'+a+'_minus_'+b]=Q[f+a]-Q[f+b]
    for rule,table in [('R',qr),('RV',qj)]:
        for a in ('raw','half','full'):
            fixed=(Q[a]+Q['unit_'+a])/2
            extra['Q_both_'+rule+'_minus_'+a]=table-fixed
        for a in ('equal','head','dKN'):
            extra['Q_actual_'+rule+'_minus_'+a]=where('Q','actual',rule)-Q[a]
    extra['Q_actual_full_minus_equal']=Q['full']-Q['equal']
    extra['Q_actual_vs_unit_effect']=extra['Q_actual_full_minus_half']-extra['Q_unit_full_minus_half']
    extra['E_actual_vs_unit_effect']=extra['E_actual_GG_minus_GL']-extra['E_unit_GG_minus_GL']
    return [p,q],extra


def bootstrap(arms):
    rng=np.random.Generator(np.random.PCG64(150115))
    index_hash=hashlib.sha256()
    d=np.column_stack([arm[:,0]for arm in arms])
    sim=[]
    for _ in range(100):
        idx=rng.integers(96,size=(500,96),dtype=np.int64)
        index_hash.update(idx.astype('<i8').tobytes())
        bins=np.zeros((500,96),dtype=np.int64)
        np.add.at(bins,(np.arange(500)[:,None],idx),1)
        sim.append((bins@d)/96)
    sample=np.concatenate(sim,axis=0)
    means=np.array([fmean(d[:,k])for k in (0,1)])
    # Exact constants excluded before standardization.
    se=np.array([np.std(sample[:,k],ddof=1) if np.ptp(d[:,k])>0 else 0. for k in (0,1)])
    valids=np.flatnonzero(se>1.e-12)
    c=None
    if len(valids):
        t=np.column_stack([np.abs(sample[:,k]-means[k])/se[k] for k in valids])
        c=float(np.percentile(t.max(axis=1),95.))
    out={}
    for k,name in enumerate(MAIN):
        regular=k in valids
        ci=None if not regular else [means[k]-c*se[k],means[k]+c*se[k]]
        out[name]=dict(mean=means[k],sd=se[k],nonconstant=regular,
            ordinary95=list(np.quantile(sample[:,k],[.025,.975])),simultaneous95=ci,
            excludes_zero=bool(regular and (ci[1]<0 or ci[0]>0)),
            beyond_positive_two=bool(regular and ci[0]>2),
            beyond_negative_two=bool(regular and ci[1]<-2),table=d[:,k].tolist(),**stats(arms[k]))
    return dict(draws=50000,parents=96,seed=150115,sha256_indices=index_hash.hexdigest(),
                ddof=1,critical=c,columns=out)

def frozen_choices(e,q):
    sel={'E':{},'Q':{}}
    for bg in ('actual','unit'):
        sel['E'][bg]={}
        for k in ('joint','R','RV','position','post','postRV','KL1','median_KL1','sequence'):
            summary=e['summary'][bg][k]
            c='GL' if summary['GL']<=summary['GG']+1.e-9 else 'GG'
            require(e['choices'][bg][k]==c,'E calibration')
            sel['E'][bg][k]=c
        sel['Q'][bg]={}
        for k in ('R','RV','RAV','KLpos'):
            if k not in q['choice'][bg]:
                continue
            # Verify the original OOF choice without looking at any text labels.
            cands=['raw','half','full']
            vals={n:fmean(r[bg][n][k] for r in q['rows'])for n in cands}
            c=next(a for a in cands if vals[a]<=min(vals.values())+1.e-9)
            require(q['choice'][bg][k]==c,'Q calibration')
            sel['Q'][bg][k]=c
    require(e['choice']==sel['E']['actual']['joint'],'E joint')
    return sel


def verify(results,rows,cal):
    require(results['schema']=='r15-new-stats-v1' and results['n']==96
            and results['turns_per_parent']==2 and results['arm_parent_rows']==1440,'schema')
    same(results['selected'],cal,'calibration')
    sets=collect(rows)
    for m,aa in sets.items():
        require(set(results['arms'][m])==set(aa),'arms')
        for name,matrix in aa.items():
            means={key:fmean(matrix[:,j]) for j,key in enumerate(COLUMNS)}
            means.update(U_by_subset=splits(matrix[:,0]),median_KL1=median(matrix[:,-1]),
                         median_U=median(matrix[:,0]),n=96)
            same(results['arms'][m][name],means,'arm '+m+'/'+name)
    main,extra=paired(sets['E'],sets['Q'],cal)
    same(results['primary'],bootstrap(main),'primary')
    same(results['secondary'],{k:stats(v)for k,v in extra.items()},'secondary')
    return dict(ok=True,paired_parents=96,paired_rows=1440,primary=len(main),
                descriptive=len(extra),index_sha256=results['primary']['sha256_indices'])


def run(pub):
    f=pub/'new_scores.csv'
    results=loaded(pub/'new_stats.json')
    require(H(f)==results['source']['score_table'],'public score digest')
    with f.open(encoding='utf8',newline='')as stream:
        rows=list(csv.DictReader(stream))
    for m in ACTIONS:
        name=m+'_cal.json'
        require(H(pub/name)==results['source']['calibration'][name],'calibration digest')
    cal=frozen_choices(loaded(pub/'E_cal.json'),loaded(pub/'Q_cal.json'))
    verdict=verify(results,rows,cal)
    print(json.dumps(verdict,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('public',nargs='?',type=Path,default=PUB)
    run(parser.parse_args().public)
