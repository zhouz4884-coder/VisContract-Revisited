"""Fixed-model cross-model comparisons on the 288 preselected images. Never resample model×question pairs independently."""
import numpy as np,pandas as pd,json
from pathlib import Path
from board import R,cij
from probe_summary import ci,sha
from row_controls import METHODS
def panel():
    order='Q3ILHG'
    tags=[x for x in order if (R/('Row'+x+'_scores.csv')).exists()]
    if not tags:return
    panels=[]
    for tag in tags:
        d=pd.read_csv(R/('Row'+tag+'_scores.csv'),dtype={'qid':str})
        assert d.image.is_unique and d.qid.is_unique
        panels.append(d.assign(tag=tag))
    f=pd.concat(panels,ignore_index=True)
    assert f.groupby(['task','qid','image']).size().eq(len(tags)).all()
    weights={'complete':{t:1/len(tags)for t in tags}}
    if len(tags)==6:
        weights['lineage']={'Q':.1,'I':.1,'3':.2,'H':.2,'L':.2,'G':.2}
        weights['nonqwen']={'H':1/3,'L':1/3,'G':1/3}
    else:weights={'partial_early':weights['complete']}
    comparisons=[('sqrt',v)for v in METHODS[:-1] if v!='sqrt']+[('sqrt_ring','uniform_ring'),('shared','flat'),('direct','prefix'),
                   ('single','direct'),('uniform','flat'),('linear','uniform'),('linear','direct'),('weighted','direct')]
    rows=[];summary=[];scores=METHODS[:-1]
    for task,u in f.groupby('task'):
        frame=u.set_index(['image','tag'])[scores]
        draws=np.random.default_rng(20261228).integers(u.image.nunique(),size=(50000,u.image.nunique()))
        for key,wt in weights.items():
            g=sum(w*frame.xs(tag,level='tag').sort_index() for tag,w in wt.items())
            assert len(g)==u.image.nunique() and not g.isna().any().any()
            summary.append(dict(panel=key,models=' '.join(wt),task=task,images=len(g),**g.mean().to_dict()))
            for m,z in comparisons:
                a=(g[m]-g[z]).values
                rec=dict(panel=key,task=task,method=m,baseline=z,n=len(a),
                    wins=int((a>1e-6).sum()),losses=int((a< -1e-6).sum()))
                cij(rec,'gap',ci(a))
                alpha=.025/(2*len(comparisons))
                rec['adjusted_low'],rec['adjusted_high']=np.quantile(a[draws].mean(1),[alpha,1-alpha])
                gaps={t:float((frame.xs(t,level='tag')[m]-frame.xs(t,level='tag')[z]).mean()) for t in wt}
                rec['model_wins']=sum(v>1e-6 for v in gaps.values())
                if len(wt)>1:
                    loo=[sum(w*gaps[t]for t,w in wt.items()if t!=k)/(1-wt[k])for k in wt]
                    rec['loo_min']=min(loo);rec['loo_max']=max(loo)
                rows.append(rec)
    g=pd.DataFrame(summary);h=pd.DataFrame(rows)
    g.to_csv(R/'row_panel.csv',index=False);h.to_csv(R/'row_gaps.csv',index=False)
    print(g[['panel','models','task','bf','high','prefix','direct','weighted','flat','uniform','linear','mass','sqrt','sqrt_ring']].round(3).to_string(index=False))
    if len(tags)==6:print(h[(h.panel=='complete')&(h.method=='sqrt')&h.baseline.isin(['direct','uniform','linear','mass','prefix'])][['task','baseline','gap','low' if 'low'in h else 'gap_low','gap_high','adjusted_low','adjusted_high','model_wins','loo_min','loo_max']].round(3).to_string(index=False))
if __name__=='__main__':panel()