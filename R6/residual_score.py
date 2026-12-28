"""Resample matched two-image donor sets, never count a borrowed image as a new replicate."""
from score import R,P,get,put,grade,digest,tab
import numpy as np,pandas as pd,json,sys
def run(tag):
    base='Residual'+tag;a=get(base);v=[]
    for x in a['items']:
        r=dict(tag=tag,task=x['set'],ix=x['ix'],pair=x['pair'],image=x['src'],donor_src=x['donor'],qid=x['qid'])
        assert x['out']['keep']==x['out']['duplicate'] and x['dup']
        for key,ans in x['out'].items():
            r[key]=grade(r['qid'],ans['text']);r['kl_'+key]=x['first'][key]
        for k,sign in [('',1),('kl_',-1)]:
            r[k+'benefit']=sign*(r[k+'keep']-r[k+'absent'])
            r[k+'identity']=sign*(.5*(r[k+'keep']+r[k+'alternative'])-r[k+'donor'])
            for u in ('shift','mean','zero','uncorrected','alternative'):
                r[k+'vs_'+u]=sign*(r[k+'keep']-r[k+u])
        v.append(r)
    f=pd.DataFrame(v);assert len(f)==192 and f.qid.is_unique and f.image.is_unique
    f.to_csv(R/(base+'_scores.csv'),index=False)
    rows=[]
    for label,g in f.groupby('task'):
        assert g['pair'].nunique()==48
        for _,part in g.groupby('pair'):
            assert len(part)==2 and set(part.image)==set(part.donor_src)
        v=g.groupby('pair').mean(numeric_only=True)
        r=dict(tag=tag,task=label,pairs=len(v),n=len(g))
        for key in v:
            if key!='ix':tab(r,key,v[key].values,12)
        rows.append(r)
        print(tag,label,{k:round(r[k],2)for k in ('full','absent','keep','alternative','donor','zero','shift','mean','identity','identity_lo','identity_hi')})
    put(base+'_summary',dict(hash=digest(R/(base+'.json')),rows=rows))
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
    rows=[r for f in R.glob('Residual?_summary.json')for r in json.loads(f.read_bytes())['rows']]
    if rows:pd.DataFrame(rows).to_csv(R/'residual.csv',index=False)