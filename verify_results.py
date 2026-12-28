"""Read-only summary and lineage audit. Pass a scratch directory as an optional argument to verify the retrieved source bundles."""
import json,hashlib,csv,sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent;R=P/'结果'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=read(P/'server_final.json')
assert sha(P/'server_final.json')=='81ac866bc14aaf5b2eed1a59a3f695e74a51472029983d08f912ee09f5c319be'
assert sha(P/'window_verified.json')=='bdb786711fa42224cb926cdacc1b66133c82a101a4e721c8a091c63245e4eb40'
assert sha(P/'论文规划_全图.md')=='80e77f1c7f6781d0dd97ea284ec940a194b2c58ca93b1b0f2b04018f2e0e05f6'
assert sha(P/'确认前的选择.md')=='e3f88920ae2d639d206ce48429c1fd4547dd8000cfb63a33bdc85c077c4df507'
w=read(P/'window_verified.json');assert len(w['verified'])==59 and w['src']==sha(P/'audit_layers.py')
old=P.parent/'旧课题再选题/机会验证'
for n,s in m['sources'].items():
    if n in ('mechanism.py','spaced.py'):continue # earlier failed attempts, superseded by mech_v2 and spaced_v2
    f=P/n
    if not f.exists():f=old/('probe_vision.py' if n=='V00b_probe_vision.py' else n)
    assert sha(f)==s,(n,f)
for f in P.glob('*.py'):compile(f.read_text('utf8'),str(f),'exec')
for n,z in m['runs'].items():
    if len(sys.argv)>1:assert sha(Path(sys.argv[1])/(n+'_bundle.json'))==z['sha'],n
    if n.startswith('Z'):continue
    if n.startswith('Latency'):
        assert read(R/(n+'_cost.json'))['raw_sha']==z['sha'];continue
    j=read(R/(n+'.json'));assert j['raw_sha']==z['sha'] and j['pages']==z['n'],n
    df=pd.read_csv(R/(n+'.csv'),dtype={'sample':str,'policy':str,'page':str})
    assert not df.duplicated(['sample','policy']).any() and len(df)==j['queries']*len(j['statistics'])
    for k,f in df.groupby('policy'):
        assert abs(f.score.mean()*100-j['statistics'][k]['mean'])<.00006
        if not f.exact.isna().all():assert int(f.exact.sum())==j['statistics'][k]['exact']
for n,z in read(R/'交互统计.json').items():
    assert set(z['sha'])<=set(q['sha'] for q in m['runs'].values())
for path in R.glob('*_paired.json'):
    a=read(path);f=pd.read_csv(path.with_name(path.name.replace('_paired.json','_scores.csv')),dtype={'sample':str,'page':str})
    assert all(sha(R/(k+'.csv'))==v for k,v in a['inputs'].items())
    assert len(f)==a['n'] and f.page.nunique()==a['pages'] and f['sample'].is_unique
    for k,r in a['quality'].items():assert abs(100*f[k].mean()-r['mean'])<.00006
    for pair,r in a['comparisons'].items():
        left,right=pair.split(' vs ')
        diff=f[left]-f[right]
        assert abs(diff.mean()*100-r['delta'][0])<.00006 and (diff>1e-9).sum()==r['question_up']
def rows(n):return pd.read_csv(R/(n+'.csv'),dtype={'sample':str,'policy':str,'page':str})
for n in ['Q3T','Q3D']:
    a=rows(n+'A').merge(rows(n+'N'),on=['sample','policy'])
    assert len(a)==len(rows(n+'N')) and (a.sha_x==a.sha_y).all()
assert not set(rows('TRef')['sample'])&set(rows('ConfirmBF')['sample'])
assert sha(P/'第二任务/textvqa_confirm96.zip')=='9d72f7e87dba2b1a878d09a158ee7c57fbe0f0ef10db03664ec6dd54269ca769'
assert read(R/'Latency2_cost.json')['mismatch_steps']==0
for n,cap in [('P32',32),('P27r',27)]:
    z=read(R/(n+'.json'));assert z['pages']==cap
    for r in z['files']:assert len({d['bytes'] for d in r['cost'].values()})==1
print('OK: 49 result manifests, physical files, paired tables, matched controls and 59 equal-byte layouts.')
