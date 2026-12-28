"""Stress tests for held-out plans. Keep full sets in the primary estimates."""
from score import get,R,tab
import numpy as np,pandas as pd,sys
def run(keys):
    records=[];sensitivity=[]
    for k in keys:
        a=get('Confirm'+k)['items'];b=get('General'+k)['items']
        assert len(a)==96 and len(b)==192
        t=pd.read_csv(R/('Confirm'+k+'_scores.csv'));u=pd.read_csv(R/('General'+k+'_scores.csv'))
        matched={}
        for i,(x,y)in enumerate(zip(a,b[:96])):
            for key in ('src','qid','inputs'):assert x[key]==y[key]
            assert x['qid']==t.qid.iloc[i]==u.qid.iloc[i]
            for xa,rows in x['rows'].items():
                for ya,p in y['rows'].items():
                    if rows!=p or xa=='repeat'or ya=='duplicate':continue
                    matched.setdefault((xa,ya),[]).append((x['answers'][xa]==y['answers'][ya],t[xa].iloc[i]-u[ya].iloc[i]))
        for (left,right),summ in matched.items():
            if len(summ)!=96:continue
            same,delta=np.array(summ).T
            records.append(dict(tag=k,confirm=left,general=right,matched=len(same),same=int(same.sum()),
                               delta=delta.mean(),absdiff=np.abs(delta).mean(),grade_diff=int((delta!=0).sum())))
        for task,g in u.groupby('task'):
            for lhs,rhs in [('reader','equal'),('last','equal'),('reader','last'),('reader','joint'),('reader','previous')]:
                diff=(g[lhs]-g[rhs]).values
                bad=(g['trunc_'+lhs]+g['trunc_'+rhs]).to_numpy()>0
                keep=(g.suffix!=33).values
                r=dict(tag=k,task=task,lhs=lhs,rhs=rhs,n=len(g),non33=int(keep.sum()),maxlen=int(g.suffix.max()),
                       at_limit=int(bad.sum()),wins=int((diff>0).sum()),losses=int((diff<0).sum()))
                tab(r,'primary',diff,4)
                tab(r,'no_limit',diff[~bad],4)
                tab(r,'no33',diff[keep],4)
                # pessimistic lower bound for the observed sample only, no CI for unknown future labels
                r['empirical_floor_if_truncated_all_lose']=float(np.where(bad,-100,diff).mean())
                sensitivity.append(r)
    a=pd.DataFrame(records);b=pd.DataFrame(sensitivity)
    a.to_csv(R/'equivalent_allocations.csv',index=False);b.to_csv(R/'general_controls.csv',index=False)
    print(a[a.confirm=='full'].to_string(index=False))
    print(b[(b.lhs=='reader')&(b.rhs=='equal')][['tag','task','wins','losses','primary','no_limit','no_limit_family_lo','no33','no33_family_lo','at_limit','empirical_floor_if_truncated_all_lose']].round(2).to_string(index=False))
if __name__=='__main__':run(sys.argv[1]if len(sys.argv)>1 else 'NMBE')