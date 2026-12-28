"""Descriptive cross-selector stability. All weights fixed; shared pages are the 96 independent resampling units."""
import pandas as pd,numpy as np
from summary7 import *
def records(stage):
    frames=[pd.read_csv(R/(stage+k+'_scores.csv')).set_index('image')for k in 'NMBE']
    assert all(q.index.equals(frames[0].index)and q.qid.equals(frames[0].qid)for q in frames)
    def mean(label):return np.mean([g[label].values for g in frames],axis=0)
    return frames,mean
def report():
    a,get=records('Gate');out=[]
    for k in ('div','exact','grid','ind','cycle'):
        row=dict(selector=k)
        for t in ('flat','last','equal','prev'):row[t]=float(get(k+'_'+t).mean())
        for t in ('flat','prev','equal'):
            gap=get(k+'_last')-get(k+'_'+t)
            tab(row,'vs_'+t,gap,15)
        out.append(row)
    s=pd.DataFrame(out);s.to_csv(R/'by_selector.csv',index=False)
    others={}
    for m,n in [('div_last','exact_last'),('div_last','grid_last'),('div_last','ind_last'),('div_last','cycle_last'),('local_shared','local_private'),
        ('raw_shared','raw_writer'),('unit_shared','unit_writer'),('unit_shared','unit_abs'),('raw_shared','raw_abs')]:
        tab(others,m+'-'+n,get(m)-get(n),9)
    put('sensitivity',others)
    print(s[['selector','flat','last','vs_flat','vs_flat_family_lo','vs_flat_family_hi','vs_prev','vs_equal']].round(3).to_string(index=False))
    print({k:round(v,3)for k,v in others.items()if k.startswith('local')or not k.endswith(('_lo','_hi'))})
if __name__=='__main__':report()