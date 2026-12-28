"""Independent checks on support coverage and calibration concentration. Rerun after final head retrieval."""
import json,numpy as np,pandas as pd
from summary7 import *
import bridge_plan as bp
def run(keys):
    heads=[];overlaps=[];diag=[]
    for k in keys:
        z=read('Gate'+k);e=z['env'];cal=e['scores'];r=e['prior'];h=r['heads']
        a=np.array([v['grad']for v in cal]);mass=abs(a).sum((1,2))
        drop=[]
        for j in range(len(cal)):
            # Compute the scores explicitly rather than relying on a different holdout size in the runtime solver.
            b=np.delete(a,j,axis=0);g=np.array(r['owner'])
            per=np.repeat(np.array(r['price'])//h,h).tolist();d={}
            for name,t in [('raw',b),('unit',b/abs(b).sum((1,2),keepdims=True))]:
                for method in ('writer','abs','shared'):
                    if method=='writer':values=abs(t[:,:len(r['price'])]).mean(0)
                    else:
                        idx=[t[:,g==v]for v in range(len(r['price']))]
                        values=np.stack([abs(x.sum(1)).mean(0) if method=='shared'else abs(x).sum(1).mean(0)for x in idx])
                    d[name+'_'+method]=bp.vp.allocate(values.reshape(-1),per,e['cap'])
            drop.append(d)
        for name,p in e['chosen'].items():
            last=h*(len(r['price'])-1)
            ct=lambda m:sum(t>=last for t in m)
            heads.append(dict(tag=k,method=name,tail_heads=ct(p),tail_all_possible=h,
              max_share=mass.max()/mass.sum(),effective=(mass.sum()**2/(mass@mass)),loo_same=sum(s[name]==p for s in drop),
              loo_min=min(ct(s[name])for s in drop),loo_max=max(ct(s[name])for s in drop),
              min1=sum(ct(s[name])>0 for s in drop)))
        u=pd.read_csv(R/('Gate'+k+'_scores.csv'));f=pd.read_csv(R/('File'+k+'_scores.csv'))
        assert (u.qid==f.qid).all()and(u.image==f.image).all()
        for col in ['full','div_flat','div_last','div_equal','div_prev']:
            overlaps.append(dict(tag=k,policy=col,same_score=int((u[col]==f[col]).sum()),
                 mean_diff=(u[col]-f[col]).mean(),mean_abs=(u[col]-f[col]).abs().mean()))
        for kind in ['ind','cycle','div','exact','grid']:
            h0=u[[kind+'_flat',kind+'_equal',kind+'_last',kind+'_prev']]
            d=dict(tag=k,ranking=kind)
            for label,parts in [('glob_vs_flat',('equal','flat')),('last_vs_flat',('last','flat')),('last_vs_glob',('last','equal')),('last_vs_prev',('last','prev'))]:
                gap=h0[kind+'_'+parts[0]]-h0[kind+'_'+parts[1]]
                tab(d,label,gap.values,20)
            diag.append(d)
    pd.DataFrame(heads).to_csv(R/'gate_stability.csv',index=False)
    pd.DataFrame(overlaps).to_csv(R/'readback_drift.csv',index=False)
    pd.DataFrame(diag).to_csv(R/'support_ablation.csv',index=False)
    print(pd.DataFrame(heads)[['tag','method','tail_heads','loo_min','loo_max','loo_same','max_share']].round(2).to_string(index=False))
if __name__=='__main__':run(sys.argv[1]if len(sys.argv)>1 else 'NMBE')
