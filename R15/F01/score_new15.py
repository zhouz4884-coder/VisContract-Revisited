"""Controlled local scoring for R15 only. Use python -B score_new15.py after both runs.
No private inputs or references are opened on import or by the public verifier.
"""
from __future__ import annotations
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE / 'public'
WORK = HERE.parent / '_new'
N, DRAWS, SEED = 96, 50000, 150115
MANIFEST = '052110e79db1ce4fdee645db19f10714c280489e2d19b6721959b7f9efc225ee'
SOURCE_CHECK = '692b4adf053064e9ef95a9182ce884369de3dd40fae214f78ef15dbc2cd7489f'
SCORER = '2d993353a1cf52dfed7ba94f45bcb30cc74eace4ce8a9f275b78fc81b3dd0910'
UNLOCATED = (2,8,13,28,55,75,76,78,90)
ARMS = {'E': ('BF','GL','GG','unit_GL','unit_GG'),
        'Q': ('BF','raw','half','full','unit_raw','unit_half','unit_full','equal','head','dKN')}
METRICS = ('U','first','second','soft','soft1','soft2','both','exact1','exact2','cut1','cut2','same1','KL1')
GATES = ('E_fixed_GG_minus_selected','Q_RV_minus_R')
TOL=1.e-9


def need(x,msg='integrity check failed'):
    if not x:
        raise ValueError(msg)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def strict(f):
    need(f.is_file() and not f.is_symlink() and f.resolve(strict=True)==f,'missing or redirected file')
    return f


def unique(pairs):
    out={}
    for k,v in pairs:
        need(k not in out,'duplicate JSON key')
        out[k]=v
    return out


def read(f,expected=None):
    raw=strict(f).read_bytes()
    need(expected is None or sha(raw)==expected,'invalid digest')
    return json.loads(raw,object_pairs_hook=unique)


def write(f,b):
    need(f.parent==PUBLIC and f.resolve()==f,'only approved output')
    if f.exists():
        need(strict(f).read_bytes()==b,'preserve prior output')
        return
    tmp=f.with_name(f'.{f.name}.{os.getpid()}.part')
    with tmp.open('xb') as w:
        w.write(b)
        w.flush()
        os.fsync(w.fileno())
    os.link(tmp,f)
    tmp.unlink()


def choices(e,q):
    ans={'E':{},'Q':{}}
    for bg in ('actual','unit'):
        ee=e['choices'][bg]
        qq=q['choice'][bg]
        need({'joint','R','RV','position','post','postRV','KL1','median_KL1','sequence'}<=set(ee),'E calibration rules')
        need({'R','RV'}<=set(qq),'Q calibration rules')
        ans['E'][bg]={k:ee[k] for k in ('joint','R','RV','position','post','postRV','KL1','median_KL1','sequence')}
        ans['Q'][bg]={k:qq[k] for k in ('R','RV','RAV','KLpos') if k in qq}
        need(all(a in ('GL','GG') for a in ans['E'][bg].values()),'E frozen candidate')
        need(all(a in ('raw','half','full') for a in ans['Q'][bg].values()),'Q frozen candidate')
    need(e['choice']==ans['E']['actual']['joint'],'E main choice not frozen joint')
    return ans


def binary(v):
    need(type(v) in (bool,int) and v in (0,1),'invalid indicator')
    return int(v)


def public_stats(cell):
    kl=cell['KL1']
    need(type(kl) in (float,int) and np.isfinite(kl) and kl>=-1.e-5,'first-token KL')
    return dict(KL1=float(kl),cut1=binary(cell['cut1']),cut2=binary(cell['cut2']),same1=binary(cell['same1']))


def read_inputs():
    """Two passes, first receipts, then decoded output shape, then return for grading."""
    m=read(HERE/'new15_hd_manifest.json',MANIFEST)
    check=read(HERE/'new15_source_check.json',SOURCE_CHECK)
    need(m['n']==len(m['rows'])==N and check['manifest']==MANIFEST,'input manifest')
    need(tuple(sorted({r['j']for r in check['rows'] if not r['source_either']}))==UNLOCATED,'fixed subgroup')
    need(len({r['source'] for r in m['rows']})==N,'repeated report')
    cal_files={tag:PUBLIC/(tag+'_cal.json') for tag in ARMS}
    cal=choices(read(cal_files['E']),read(cal_files['Q']))
    locked={f.name:sha(strict(f).read_bytes()) for f in cal_files.values()}
    locks={}
    for tag in ARMS:
        lf=HERE/f'new_{tag}.lock.json'
        obj=read(lf)
        need(obj['manifest']==MANIFEST and obj['calibration']==locked[tag+'_cal.json'],'generation lock')
        need(set(obj['arms'])==set(ARMS[tag]) and len(obj['arms'])==len(ARMS[tag]),'arm lock')
        locks[tag]=sha(strict(lf).read_bytes())
        locked[lf.name]=locks[tag]
    paths=[]
    public_hash=hashlib.sha256()
    for tag,names in ARMS.items():
        for j,row in enumerate(m['rows']):
            need(j==row['j'],'input order')
            name=f'{j:03d}.json'
            pf=PUBLIC/('new'+tag)/name
            public_raw=strict(pf).read_bytes()
            public_hash.update(hashlib.sha256(public_raw).digest())
            pub=json.loads(public_raw,object_pairs_hook=unique)
            need(pub['model']==tag and pub['j']==j and set(pub['arms'])==set(names),'public coverage')
            need(pub['input']==row['sha'] and pub['lock']==locks[tag],'input or execution mismatch')
            need(type(pub.get('archive')) is str and len(pub['archive'])==64 and pub['archive_bytes']>0,'archive info')
            aux={a:public_stats(pub['arms'][a]) for a in names}
            need(aux['BF']['same1'] and abs(aux['BF']['KL1'])<1.e-5,'teacher identity')
            private=strict(WORK/'generated'/tag/name)
            need(sha(private.read_bytes())==pub['answer_receipt'],'payload hash mismatch')
            paths.append((tag,j,aux,private,pub['answer_receipt']))
    need(len(paths)==2*N,'both models required before scoring')
    data=[]
    for tag,j,aux,f,h in paths:
        r=read(f,h)
        need(r['model']==tag and r['j']==j and set(r['arms'])==set(ARMS[tag]),'answer coverage')
        need(all(type(pair)is list and len(pair)==2 and all(isinstance(a,str)for a in pair)
                 for pair in r['arms'].values()),'answer count')
        data.append((tag,j,aux,r['arms']))
    return data,cal,dict(coverage=len(data),calibration=locked,ordered_public_record_set=public_hash.hexdigest(),
                         manifest=MANIFEST,scorer=SCORER)


def score(data,grade):
    need(len(data)==2*N,'incomplete submission')
    out=[]
    for tag,j,aux,arms in data:
        for name in ARMS[tag]:
            raw=grade(j,*arms[name])
            row=dict(model=tag,j=j,arm=name,first=raw['first'],second=raw['second'],
                     U=raw['U'],soft1=raw['soft1'],soft2=raw['soft2'],soft=raw['soft'],
                     exact1=int(raw['first']==100.),exact2=int(raw['second']==100.),
                     both=int(raw['U']==100.),**aux[name])
            if name=='BF':
                first=row['first']
            elif row['same1']:
                need(row['first']==first,'teacher first-answer scores')
            out.append(row)
    return out


def matrix(rows):
    need(len(rows)==N*sum(map(len,ARMS.values())),'wrong arm count')
    a={(m,k):np.full((N,len(METRICS)),np.nan)for m in ARMS for k in ARMS[m]}
    for r in rows:
        matrix=a[r['model'],r['arm']]
        j=r['j']
        need(0<=j<N and np.isnan(matrix[j,0]),'duplicate')
        matrix[j]=[float(r[k]) for k in METRICS]
    for y in a.values():
        need(np.isfinite(y).all(),'nonfinite')
        need(np.all((y[:,:6]>=0)&(y[:,:6]<=100)),'scores on 0 to 100')
        need(np.all((y[:,6:12]==0)|(y[:,6:12]==1)),'binary metrics')
        need(np.array_equal(y[:,0],np.minimum(y[:,1],y[:,2])),'U')
        need(np.array_equal(y[:,3],np.minimum(y[:,4],y[:,5])),'soft U')
        need(np.array_equal(y[:,1:3],np.where(y[:,4:6]>50.,y[:,4:6],0.)),'strict ANLS')
        need(np.array_equal(y[:,6:9],y[:,:3]==100.),'paired and per-turn exact')
    return a


def split_values(x):
    return {'mean':float(x.mean()),'first48':float(x[:48].mean()),'last48':float(x[48:].mean()),
            'located87':float(np.delete(x,UNLOCATED).mean())}


def mean_summary(y):
    a={k:float(m) for k,m in zip(METRICS,y.mean(axis=0),strict=True)}
    a.update(U_by_subset=split_values(y[:,0]),median_KL1=float(np.median(y[:,-1])),
             median_U=float(np.median(y[:,0])),n=N)
    return a


def delta(y):
    out=mean_summary(y)
    out.pop('U_by_subset')
    out.pop('median_U')
    out.pop('median_KL1')
    x=y[:,0]
    return dict(by_metric=out,U=split_values(x),drop_best=float((x.sum()-x.max())/(N-1)),
                wins=int((x>TOL).sum()),ties=int((abs(x)<=TOL).sum()),losses=int((x< -TOL).sum()),
                positive_U=float(np.maximum(x,0).sum()),negative_U=float(np.minimum(x,0).sum()),
                median_delta_U=float(np.median(x)),median_delta_KL1=float(np.median(y[:,-1])),
                first_better=int((y[:,1]>TOL).sum()),first_worse=int((y[:,1]< -TOL).sum()),
                first_fixed_sum=float(np.maximum(y[:,7],0).sum()),first_lost_sum=float(-np.minimum(y[:,7],0).sum()),
                second_fixed_sum=float(np.maximum(y[:,8],0).sum()),second_lost_sum=float(-np.minimum(y[:,8],0).sum()),
                both_fixed_sum=float(np.maximum(y[:,6],0).sum()),both_lost_sum=float(-np.minimum(y[:,6],0).sum()))


def main_family(X):
    need(X.shape==(96,2),'family')
    idx=np.random.default_rng(SEED).integers(0,N,size=(DRAWS,N),dtype=np.int64)
    samples=np.empty((DRAWS,2))
    for i in range(0,DRAWS,1000):
        samples[i:i+1000]=X[idx[i:i+1000]].mean(axis=1)
    means=X.mean(axis=0)
    sd=samples.std(axis=0,ddof=1)
    sd[np.ptp(X,axis=0)==0]=0.
    use=sd>1.e-12
    if use.any():
        max_t=np.max(np.abs((samples[:,use]-means[use])/sd[use]),axis=1)
        critical=float(np.quantile(max_t,.95))
    else:
        critical=None
    result={}
    for k,name in enumerate(GATES):
        active=bool(use[k])
        ci=[float(means[k]+s*critical*sd[k]) for s in (-1,1)] if active else None
        result[name]=dict(mean=float(means[k]),ordinary95=np.percentile(samples[:,k],[2.5,97.5]).tolist(),
            sd=float(sd[k]),nonconstant=active,simultaneous95=ci,
            excludes_zero=bool(active and (ci[0]>0 or ci[1]<0)),
            beyond_positive_two=bool(active and ci[0]>2),beyond_negative_two=bool(active and ci[1]<-2),
            table=X[:,k].tolist())
    return dict(draws=DRAWS,parents=N,seed=SEED,sha256_indices=sha(idx.astype('<i8').tobytes()),
                ddof=1,critical=critical,columns=result)

def estimates(rows,cal,source):
    y=matrix(rows)
    arms={m:{a:mean_summary(y[m,a]) for a in ARMS[m]}for m in ARMS}
    e={};q={};comparisons={}
    for bg in ('actual','unit'):
        prefix='' if bg=='actual' else 'unit_'
        ef=lambda k:y['E',prefix+k]
        qf=lambda k:y['Q',prefix+k]
        ec,qc=cal['E'][bg],cal['Q'][bg]
        e[bg]={k:ef(a) for k,a in ec.items()}
        q[bg]={k:qf(a) for k,a in qc.items()}
        comparisons['E_'+bg+'_GG_minus_GL']=delta(ef('GG')-ef('GL'))
        for rule,z in e[bg].items():
            comparisons['E_'+bg+'_GG_minus_'+rule]=delta(ef('GG')-z)
        comparisons['Q_'+bg+'_RV_minus_R']=delta(q[bg]['RV']-q[bg]['R'])
        for rule,z in q[bg].items():
            for action in ('raw','half','full'):
                comparisons['Q_'+bg+'_'+rule+'_minus_'+action]=delta(z-qf(action))
        for a,b in [('full','half'),('full','raw'),('half','raw')]:
            comparisons[f'Q_{bg}_{a}_minus_{b}']=delta(qf(a)-qf(b))
    for k in ('R','RV'):
        for action in ('equal','head','dKN'):
            comparisons['Q_actual_'+k+'_minus_'+action]=delta(q['actual'][k]-y['Q',action])
        for action in ('raw','half','full'):
            diff=.5*(q['actual'][k]-y['Q',action])+.5*(q['unit'][k]-y['Q','unit_'+action])
            comparisons['Q_both_'+k+'_minus_'+action]=delta(diff)
    comparisons['Q_actual_full_minus_equal']=delta(y['Q','full']-y['Q','equal'])
    comparisons['E_actual_vs_unit_effect']=delta((y['E','GG']-y['E','GL'])-(y['E','unit_GG']-y['E','unit_GL']))
    comparisons['Q_actual_vs_unit_effect']=delta((y['Q','full']-y['Q','half'])-(y['Q','unit_full']-y['Q','unit_half']))
    e_main=y['E','GG']-e['actual']['joint']
    q_main=.5*((q['actual']['RV']-q['actual']['R'])+(q['unit']['RV']-q['unit']['R']))
    main=main_family(np.stack([e_main[:,0],q_main[:,0]],axis=1))
    for k,d in zip(GATES,(e_main,q_main),strict=True):
        main['columns'][k].update(delta(d))
    return dict(schema='r15-new-stats-v1',n=96,turns_per_parent=2,arm_parent_rows=len(rows),
        selected=cal,source=source,primary=main,arms=arms,secondary=comparisons,
        notes=dict(arm_metrics='first second U soft1 soft2 soft on 0..100; exact1 exact2 both cut1 cut2 same1 are rates, KL1 in nat.',
                   direction='All effects left minus right. Positive score difference favors left. Positive KL means larger divergence on left.',
                   Q='actual and unit backgrounds each 1/2 including common choices; per-parent background averages count as one observation.',
                   inference='Two preselected primary U contrasts only. Confidence intervals conditional on fixed old calibration and language models. Secondary contrasts, halves and 87-subset descriptive. Constants not evidence of population equivalence.',
                   scope='Separate 2019 TAT-DQA train source, paired single-span subset, project ANLS rather than official TAT-DQA leaderboard metric. No unused confirmation data.'))


def main():
    need(__debug__ and sys.flags.dont_write_bytecode, 'use python -B without -O')
    data,cal,source=read_inputs()
    # Do not import the answer loader until all 192 envelopes are complete.
    need(sha(strict(HERE/'newgrade15.py').read_bytes())==SCORER,'scorer changed')
    import newgrade15
    need(Path(newgrade15.__file__).resolve()==HERE/'newgrade15.py','score module location')
    need(newgrade15.init()['manifest']==MANIFEST,'score population')
    rows=score(data,newgrade15.grade)
    output=io.StringIO(newline='')
    writer=csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    encoded=output.getvalue().encode('utf8')
    source['score_table']=sha(encoded)
    source['analysis_code']=sha(Path(__file__).read_bytes())
    stats=estimates(rows,cal,source)
    encoded_stats=(json.dumps(stats,ensure_ascii=False,allow_nan=False,indent=1)+'\n').encode('utf8')
    write(PUBLIC/'new_scores.csv',encoded)
    write(PUBLIC/'new_stats.json',encoded_stats)
    print('Scored',len(rows),'paired rows. Verify with python -B verify_new15.py.')
    print('SHA256',sha(encoded),sha(encoded_stats))


if __name__=='__main__':
    main()
