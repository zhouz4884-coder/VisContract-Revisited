"""Fixed-query K-only diagnostics. Marginal confidence over images, simultaneous within each metric across 24 cells."""
from probe_summary import j,ci,R,P
import numpy as np,pandas as pd,json
def main():
    keep=set(json.loads((P/'Doc_holdout/old_doc_parent.json').read_bytes())['keep_val_qids'])
    rows=[]
    for t in 'Q3ILGH':
        f=pd.read_csv(R/('Post'+t+'_metrics.csv'))
        f=f[(f.task!='doc')|f.qid.isin(keep)]
        assert f.image.is_unique and len(f)==104
        for k,h in f.groupby('task'):
            val={'tag':t,'task':k,'n':len(h)}
            for key in ('kl','v_mse','mass_abs','top'):
                plain=h['plain_'+key].values;cost=h['minmax_count_'+key].values
                d=plain-cost;v=ci(d)
                ref=np.random.default_rng(528).integers(len(h),size=(50000,len(h)))
                val[key]=plain.mean();val[key+'_count']=cost.mean();val[key+'_pct']=100*(1-cost.mean()/plain.mean())
                val[key+'_gain']=v[0];val[key+'_L']=v[1];val[key+'_H']=v[2]
                val[key+'_L24'],val[key+'_U24']=np.quantile(d[ref].mean(1),[.025/24,1-.025/24])
            rows.append(val)
    f=pd.DataFrame(rows);f.to_csv(R/'post_parentchecked.csv',index=False)
    for k in ('kl','v_mse','mass_abs','top'):
        print(k,f[k+'_pct'].min(),f[k+'_pct'].max(),(f[k+'_gain']>0).sum(),(f[k+'_L24']>0).sum())
if __name__=='__main__':main()