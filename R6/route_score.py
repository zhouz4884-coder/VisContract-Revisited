"""Endpoint effects in full-precision score-coordinate interventions, by image, with the prior seven-point centers."""
from pathlib import Path
from score import get,put,R,P,tab,plan,digest
import pandas as pd,numpy as np,json,sys
def summarize(k):
    obj=get('Route'+k);csv=[]
    targets=plan(k)['groups']['center']
    for r in obj['items']:
        for key,meta in r['layers'].items():
            check=meta['check']
            assert check[0]==check[1]==0
            d,a,b=[np.mean(meta[u])for u in ('drop','mass','within')]
            csv.append(dict(tag=k,task=r['set'],qid=r['qid'],image=r['src'],layer=int(key),
             mass=check[2],changed_mass=check[3],shift=check[4],resid=max(check[5],check[6]),
             kl=d,mass_only=a,within_only=b,mass_attribution=(d+a-b)/2,location_attribution=(d+b-a)/2,
             excess=b-a,cross=d-a-b))
    f=pd.DataFrame(csv);f.to_csv(R/('Route'+k+'_effects.csv'),index=False)
    assert f.image.nunique()==48
    out=[]
    for task,h in f.groupby('task'):
        groups=[];pivot=h.set_index(['layer','image']).sort_index()
        features=['mass','changed_mass','shift','resid','kl','mass_only','within_only','mass_attribution','location_attribution','excess','cross']
        glob=pd.concat([pivot.loc[i][features]for i in targets]).groupby(level=0).mean()
        adj=pd.concat([pivot.loc[i+q][features]for i in targets for q in [-2,2]]).groupby(level=0).mean()
        for label,df in [('centers',glob),('neighbors',adj),('diff',glob-adj)]:
            assert len(df)==24 and np.isfinite(df.values).all()
            line=dict(tag=k,task=task,test=label,n=len(df))
            for u in features:tab(line,u,df[u].values)
            out.append(line)
            if label=='centers':print(k,task,*(round(line[u],4)for u in ('kl','mass_only','within_only','excess','excess_lo','excess_hi','resid')))
    put('Route'+k+'_summary',dict(sha=digest(R/('Route'+k+'.json')),rows=out))
if __name__=='__main__':
    for k in sys.argv[1:]:summarize(k)
    rows=[r for f in R.glob('Route?_summary.json')for r in json.loads(f.read_bytes())['rows']]
    if rows:pd.DataFrame(rows).to_csv(R/'routing.csv',index=False)