"""Accuracy and interaction changes on the fixed multi-tile subset."""
from score import P,R,get,put,grade,tab,plan,digest
import pandas as pd,json,sys,numpy as np
def run():
    v=get('GridA');f=get('MainA')
    primary={x['qid']:x for x in f['items']}
    stats=[]
    for w in v['items']:
        orig=primary[w['qid']];assert orig['src']==w['src']
        r=dict(image=w['src'],qid=w['qid'],task=w['set'],tokens=w['input']['n'],length=w['input']['length'],native=int(w['control']['top_same']))
        for key,item in [('multi',w),('single',orig)]:
            g={k:grade(w['qid'],a['text'])for k,a in item['answers'].items()}
            r[key+'_full']=g['full']
            for lab,z in [('drop',-1),('keep',1)]:
                r[key+'_'+lab]=z*(g[lab+'_center']-.5*(g[lab+'_left']+g[lab+'_right']))
                r[key+'_'+lab+'_raw']=g[lab+'_center']
        stats.append(r)
    g=pd.DataFrame(stats)
    assert len(g)==48 and g.qid.is_unique
    g.to_csv(R/'GridA_scores.csv',index=False);res=[]
    for task,h in g.groupby('task'):
        s=dict(task=task,n=len(h),unmodified=int((h.tokens==169).sum()),max_len=int(h.length.max()),native=int(h.native.sum()))
        for tag in ['full','drop','keep']:
            tab(s,'multi_'+tag,h['multi_'+tag],6)
            tab(s,'single_'+tag,h['single_'+tag],6)
            tab(s,'delta_'+tag,h['multi_'+tag]-h['single_'+tag],6)
        res.append(s);print(task,{a:round(s[a],2) for a in ['native','unmodified','multi_full','single_full','multi_drop','single_drop','multi_keep','single_keep']})
    pd.DataFrame(res).to_csv(R/'tile.csv',index=False)
if __name__=='__main__':run()