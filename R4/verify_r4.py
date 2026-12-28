"""Verify local results, locks, formulas and optional input bundles."""
import sys,hashlib,json,re
from pathlib import Path
from urllib.parse import unquote
import numpy as np,pandas as pd
from recommend import solve
from blocks import verify
D=Path(__file__).resolve().parent;P=D/'scores'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def main():
    assert sha(D/'manifest.json')=='7d4105a5c5334bf91b17c85e91bdc99d70deea120ecfb5f191aac746fbfa3d13'
    assert sha(D.parent/'机制深读_20261228.md')=='8a93394834b2018d3d9bf3883c646de3e59cd48ba23c25ea763d9c4c368ffcb6'
    assert sha(D/'新页验证前.md')=='9a9a4176cad3965d22d9d651ddc324deb47e3eacbe5568e7ff86c703df5e402d'
    m=read(D/'manifest.json');assert sha(D/'grad_diag.json')==m['diag']
    for k,s in m['sources'].items():
        f=D/k
        if not f.exists():f=D.parent/k
        if not f.exists():f=D.parents[1]/'旧课题再选题/机会验证'/('probe_vision.py' if k=='V00b_probe_vision.py' else k)
        assert sha(f)==s,(k,f)
    for k,s in m['data'].items():assert sha(D.parent/('新图表样本' if 'info' in k else '新文档样本')/k)==s
    for path in D.rglob('*.py'):compile(path.read_text('utf8'),str(path),'exec')
    for k,v in m['jobs'].items():
        f=P/(k+'.json');x=read(f)
        if len(sys.argv)>1:assert sha(Path(sys.argv[1])/(k+'_bundle.json'))==v['sha']
        if 'items' in x:
            assert sha(f)==v['sha'] and len(x['items'])==v['n'];continue
        assert x['inputsha']==v['sha'] and len(x['meta'])==v['n']
        g=pd.read_csv(P/(k+'.csv'),dtype={'sample':str,'page':str})
        assert not g.duplicated(['sample','arm']).any() and len(g)==len(x['summary'])*x['questions']
        for z,t in g.groupby('arm'):assert abs(t.score.mean()*100-x['summary'][z])<.00006
    for p in P.glob('*_scores.csv'):
        z=pd.read_csv(p,dtype={'sample':str,'page':str});u=read(P/(p.name[:-11]+'.json'))
        assert z['sample'].is_unique and len(z)==u['n'] and z.page.nunique()==u['pages']
        for a,score in u['scores'].items():assert abs(z[a].mean()*100-score['score'])<.000006
        for c,val in u['paired'].items():
            a,b=c.split(' vs ')
            assert abs(100*(z[a]-z[b]).groupby(z.page).mean().mean()-val['gap'])<.00006
    for group,jobs in [('New32',['NewA','NewB']),('New72',['ConfirmA','ConfirmB'])]:
        index=m['builders'][group]['cases']
        for j in jobs:
            for r in read(P/(j+'.json'))['meta']:
                for name,z in r['cost'].items():
                    assert [z['bytes'],z['sha']]==index[name][int(r['id'])]
                    assert name=='full' or z['bytes']<=r['cost']['twelve']['bytes']
                assert r['cost']['stripes-loc']['bytes']==r['cost']['wide-loc']['bytes']
    assert set(pd.read_csv(P/'new32_scores.csv')['sample']).isdisjoint(pd.read_csv(P/'new72_scores.csv')['sample'])
    for group in ['G3cal','GIM']:
        a=solve(P/(group+'.json'),P/('FC3.json' if group=='G3cal' else 'FCI.json'))
        assert len(a['candidates'])==4 and a['winner_mask']==read(P/'decisions.json')[group]['chosen']
    verify()
    assert np.isclose(sum(read(P/'math_summary.json')['energy']),1.)
    count=0
    for p in D.rglob('*.md'):
        payload=re.sub(r'(?s)\x60{3}.*?\x60{3}','',p.read_text('utf-8-sig'))
        payload=re.sub(r'(?s)~~~.*?~~~','',payload)
        for href in re.findall(r'\]\(([^)]+)\)',payload):
            if '://' in href or href.startswith('#'):continue
            assert (p.parent/unquote(href.split('#')[0])).exists(),(p.name,href)
            count+=1
    print('OK:',len(m['jobs']),'bundles,',len(m['builders']),'writer banks,',count,'local links; locks, results and math checked.')
if __name__=='__main__':main()
