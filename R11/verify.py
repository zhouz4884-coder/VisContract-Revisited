"""Verify public R11 evidence, both original estimators, and the added CPU choice audit.
Run python -B R11/verify.py from a checkout. Requires Python 3.10+ and numpy.
No inference, network, answer keys or out-of-repository files are used.
"""
from pathlib import Path
import os,sys,csv,gzip,hashlib,json
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
import numpy as np
if not __debug__:raise RuntimeError('Use a standard Python interpreter with assertions.')
root=Path(__file__).resolve().parent
A=root/'A01'
v=A/'amendment_01/v2'
def content(p):
    assert p.resolve(strict=True)==p and p.is_relative_to(root)
    return p.read_bytes()
def rd(p):return json.loads(content(p))
def sha(p):return hashlib.sha256(content(p)).hexdigest()
def close(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=0)
def main():
    files=rd(root/'SHA256.json')
    for f,digest in files.items():assert sha(root/f)==digest,f
    print('Verified file digests:',len(files),flush=True)
    loc=rd(A/'predictions.local.lock.json')
    ful=rd(A/'predictions.full.lock.json')
    idx=rd(A/'lock_index.json')
    assert loc['layouts']==ful['layouts']==sha(A/'layouts.lock.json')
    assert ful['local']==sha(A/'predictions.local.lock.json')
    assert ful['protocol']==loc['protocol']==idx['original_sha256']['protocol.r2.lock.json']
    assert loc['locked']<ful['locked']<idx['timeline_utc']['first_dev_utc']
    for f in ['layouts.lock.json','predictions.local.lock.json','predictions.full.lock.json','verdict.json','decision_card.zh.md','amendment_01/v2/choices.lock.json']:
        assert sha(A/f)==idx['original_sha256'][f]
    for k,p in rd(A/'layouts.lock.json')['cells'].items():
        q=A/'layouts'/k
        assert sha(q/'plan.json')==p['plan']and sha(q/'calibration.json')==p['table']
        assert all(sha(q/(t+'.f32'))==h for t,h in p['assets'].items())
    verdict=rd(A/'verdict.json')
    assert sha(A/'analysis/main/decision.json')==sha(A/'verdict.json')
    assert sha(A/'analysis/main/effective.json')==verdict['effective_sha']
    d=rd(A/'analysis/main/effective.json');cells=d['units']
    assert len(d['parents'])==len(set(d['parents']))==48 and len(cells)==8
    seen=set()
    with gzip.open(A/'deployment/scored/answers.csv.gz','rt',encoding='utf-8-sig',newline='')as f:
        for row in csv.DictReader(f):
            j=int(row['j']);assert d['parents'][j]==row['parent']
            k,n,g=row['cell'],row['layout'],row['rule']
            tab='single'if row['section']=='single'else'U'
            key=(k,j,tab,n,g)
            assert key not in seen
            seen.add(key)
            expected=min(float(row['first']),float(row['second']))
            assert 0<=expected<=100 and abs(expected-float(row['U']))<1.e-10
            assert abs(expected-cells[k][tab][n][g][j])<1.e-10
    assert len(seen)==sum(len(arr)for u in cells.values()for tab in ('U','single')for modes in u[tab].values()for arr in modes.values())==77040
    print('Verified anonymous per-arm scores:',len(seen),flush=True)
    sys.path[:0]=[str(A),str(v)]
    import stat11,second11b,choice_check
    a=stat11.run(d,descriptive_ci=False)
    b=second11b.run(d,first=a)
    assert a['verdict']==b['verdict']==verdict['verdict']
    assert a['flags']==b['flags']==verdict['flags']
    for k in (str(i)for i in range(1,13)):
        for f in ('mean','ordinary','adjusted','by_parent','dev2_dev1','min_loo','max_loo','wins','losses','ties'):
            close(a['primary'][k][f],verdict['primary'][k][f])
    print('Two estimators:',a['verdict'],a['flags'],'max difference',b['agreement']['max_abs'],flush=True)
    choice_check.smoke()
    choices=rd(v/'choices.lock.json')['cells']
    with (v/'choice_by_parent.csv').open(encoding='utf-8-sig',newline='')as f:parents=list(csv.DictReader(f))
    with (v/'menu_stats.csv').open(encoding='utf-8-sig',newline='')as f:menu=list(csv.DictReader(f))
    count=0
    for k,u in cells.items():
        for panel in ('A150','A22'):
            t=u['single']if u['override'][panel]else u['U']
            q=choices[k];assert u['groups']==q['groups']
            names=[panel+'_K'+str(n)for n in range(len(q['ids']))]
            assert np.ptp(np.array([u['bytes'][n]for n in names]),axis=0).max()==0
            for method in ('F','D'):
                scores=q['panels'][panel][method]
                out=choice_check.supplement(scores['p0'],scores['pc'],*[np.asarray([t[n][r]for n in names])for r in ('0','C')],ids=q['ids'],parent_ids=d['parents'])
                z=[r for r in menu if r['sample']=='DEV'and (r['panel'],r['unit'],r['predictor'])==(panel,k,method)]
                assert len(z)==1
                for x in ('spread_raw','spread_cal','regret_w0_on_cal','regret_wc_on_cal','move_bound'):close(out[x],float(z[0][x]))
                close(out['move'].mean(),float(z[0]['G_move']))
                a0=[r for r in parents if (r['panel'],r['unit'],r['predictor'])==(panel,k,method)]
                assert len(a0)==48
                for x in a0:
                    j=int(x['index']);assert d['parents'][j]==x['parent']
                    assert abs(out['move'][j]-float(x['G_move']))<1e-8
                    count+=1
    assert count==1536
    print('Verified additional paired choices:',count)
if __name__=='__main__':main()
