"""Maintain the full generation set except for the three overlapping Doc-B pages."""
import pandas as pd,numpy as np
from parent_sensitivity import keep
from probe_summary import R,ci
x=[]
for t in 'Q3LIHG':
    f=pd.read_csv(R/f'Code{t}_scores.csv')
    for label,g in f[(f.dataset!='doc') | f.qid.isin(keep)].groupby('dataset'):
        d={'tag':t,'task':label,'n':len(g)}
        for k in ('raw','taylor','mean','fit','naive','count','ls3','ls3kv','count_both','ls3v'):d[k]=g[k].mean()
        for k in ('count','taylor','fit','mean','naive','ls3','ls3kv'):
            d[k+'_gap'],d[k+'_gapL'],d[k+'_gapU']=ci((g[k]-g.raw).values)
        x.append(d)
v=pd.DataFrame(x);v.to_csv(R/'code_parents.csv',index=False)
print(v.groupby('task')[['raw','mean','fit','taylor','naive','count','ls3']].mean().round(2))