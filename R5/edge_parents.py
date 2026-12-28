"""Remove the three earlier Doc-B pages that share parent identity with calibration."""
import pandas as pd
from parent_sensitivity import keep
from probe_summary import ci,R
v=[]
for t in 'QHLG':
    f=pd.read_csv(R/('Edge'+t+'_metrics.csv'))
    for task,g in f[(f.task!='doc')|f.qid.isin(keep)].groupby('task'):
        d={'tag':t,'task':task,'n':len(g)}
        for key in ['fraction','att_fraction','plain_KL','ls3_KL','restore_KL','damage_KL','rotate_KL','naive_KL','count_KL','damage-rotate_KL']:
            d[key],d[key+'_lo'],d[key+'_hi']=ci(g[key].values)
        v.append(d)
pd.DataFrame(v).to_csv(R/'edge_parents.csv',index=False)