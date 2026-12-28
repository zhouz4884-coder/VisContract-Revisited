"""Exclude all calibration-parent overlap, and collapse within-parent duplicates in extra Doc-A and Doc-B."""
from pathlib import Path
from probe_summary import R,ci
from parent_sensitivity import parent,source_sets
from board import cij
import pandas as pd,json,sys
def main():
    seen={parent[x]for x in source_sets()[0]}
    out=[]
    for f in sorted(R.glob('Robust?_metrics.csv')):
        x=pd.read_csv(f,dtype={'qid':str});tag=f.stem[6]
        for task,h in x.groupby('task'):
            g=h.copy()
            if task in ('doc','cal'):
                g['parent']=g.qid.map(parent);assert g.parent.notna().all()
                g=g[~g.parent.isin(seen)]
            else:g['parent']=g.image
            for mode,s in g.groupby('mode'):
                tab=s.groupby('parent')[['pred_E','tail_E','E_gap','pred_joint','tail_joint','joint_gap']].mean()
                assert len(tab)=={'cal':16,'doc':24,'chart':32}[task]
                d=dict(tag=tag,task=task,mode=mode,n=len(tab))
                for k in tab:cij(d,k,ci(tab[k].values))
                out.append(d)
    data=pd.DataFrame(out);data.to_csv(R/'robust_checked.csv',index=False)
    print(data[data.task=='doc'].pivot(index='tag',columns='mode',values='pred_E').round(3).to_string())
    print(data[(data.task=='cal')&(data['mode']=='base')][['tag','pred_E','pred_E_low','pred_E_high']].round(3).to_string(index=False))
if __name__=='__main__':main()