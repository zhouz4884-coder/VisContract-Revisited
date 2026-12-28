"""One row per model-task. Do not treat model copies, scores, seeds or layers as independent sample units."""
from score import get,put,P,R,canonical_name,tab,digest
import pandas as pd,numpy as np,sys,json
def run():
    tags=[k for k in 'GHKANMBE' if (R/(canonical_name('Main',k,'_summary')+'.json')).exists()]
    panels=[];allrows=[];ref=None
    for tag in tags:
        name=canonical_name('Main',tag)
        if tag=='B':assert name=='MainFixB'
        f=pd.read_csv(R/(name+'_scores.csv'),dtype={'qid':str})
        assert len(f)==192 and f.image.is_unique
        mapping=dict(zip(f.qid,f.image))
        if ref is None:ref=mapping
        assert ref==mapping
        d=get(name)
        for i,r in enumerate(d['items']):
            assert r['qid']==f.iloc[i].qid and r['src']==f.iloc[i].image
            f.loc[i,'raw_native_error']=r['control']['kl_to_native']
            f.loc[i,'hit']=r['control']['top_same']
            f.loc[i,'same_shape_first']=r['first']['full']
            f.loc[i,'masked_KL_excess']=.5*(r['first']['drop_left']+r['first']['drop_right'])-r['first']['drop_center']
        for task,a in f.groupby('task'):
            h=a[a['hit'].astype(bool)]
            g=dict(tag=tag,task=task,n=len(a),native_agree=len(h),native_checks=int(a.native_ids.sum()),total_native=int(a.native_ids.count()),
                  risk_control=float(a.raw_native_error.max()))
            for name in ['drop_near','keep_near','drop_two','keep_two','private_b','private_t','drop_source','keep_source']:
                tab(g,name,a[name],6 if name in ('private_b','private_t')else 12)
                g[name+'_exclude']=float(h[name].mean())
            for col in ['full','thin','drop_center','keep_center','drop_left','keep_left','drop_right','keep_right']:
                g[col]=float(a[col].mean())
            check=a[a.ordinal%2==0]if 'ordinal'in a else a[a['index']%2==0]
            if task=='chart':
                for k in ['drop_near','keep_near']:
                    g[k+'_human']=float(check[k].mean())
                    g[k+'_auto']=float(a[a['index']%2==1][k].mean())
            panels.append(g)
        allrows.append(f)
    p=pd.DataFrame(panels);p.to_csv(R/'checks.csv',index=False)
    print(p[['tag','task','native_agree','private_b','private_b_exclude','drop_near','drop_near_exclude','keep_near','keep_near_exclude']].round(3).to_string(index=False))
    # Paired interaction of models at their own predeclared probes. The old G and H R5 shared-five contrast is separate.
    v=pd.concat(allrows);difference=[]
    for task,a in v.groupby('task'):
        for key in ('private_b','drop_near','keep_near','drop_two','keep_two','keep_source'):
            unroll=a.pivot(index='image',columns='tag',values=key)
            for t in tags:
                if t=='H':continue
                z=dict(task=task,tag=t,metric=key)
                tab(z,'difference',(unroll[t]-unroll.H).values,7)
                difference.append(z)
    pd.DataFrame(difference).to_csv(R/'matched_reference.csv',index=False)
if __name__=='__main__':run()