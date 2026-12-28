"""Exploratory concentration check on the predeclared grid, including endpoint layers.
No assumption of independence between layers or models. Do not interpret sum as a joint KL."""
import json
import numpy as np,pandas as pd
from score import R,P,LOCK,canonical_name
def run():
    output=[];cases=[]
    for k in 'AKNMBEGH':
        rule=LOCK['methods'][k];G=rule['full'];L=rule['n'];p=rule['period']
        t=pd.read_csv(R/(canonical_name('Main',k)+'_layers.csv'))
        t=t[t.variant=='primary']
        for task,h in t.groupby('task'):
            a=h.pivot(index='image',columns='layer',values='risk')[list(range(L))].to_numpy()
            assert a.shape==(96,L) and (a>=0).all()
            for norm in [False,True]:
                b=a if not norm else a/(np.array(rule['price'])[rule['owner']]/min(rule['price']))
                totals=b.mean(0);orders=np.argsort(-totals,kind='stable')
                r=np.arange(L)
                phases=[(r%p)==i for i in range(p)]
                assert np.flatnonzero(phases[-1]).tolist()==G
                means=np.stack([b[:,u].mean(axis=1)for u in phases],axis=1)
                values=means.mean(0)
                for j,v in enumerate(values):
                    cases.append(dict(tag=k,task=task,per_byte=norm,phase=j,global_phase=int(j==p-1),L=L,
                            centers=' '.join(map(str,np.flatnonzero(phases[j]))),mean=v))
                count=np.random.default_rng(6122811).multinomial(len(b),np.full(len(b),1/len(b)),size=50000)
                sims=count@means/len(b)
                gap=sims[:,-1]-sims[:,:-1].max(1)
                lo,hi=np.quantile(gap,[.025/6,1-.025/6])
                output.append(dict(tag=k,task=task,per_byte=norm,L=L,period=p,global_count=len(G),
                       top3=' '.join(map(str,orders[:3])),top3_hits=int(np.isin(orders[:3],G).sum()),
                       top_k_hits=int(np.isin(orders[:len(G)],G).sum()),
                       share=totals[G].sum()/totals.sum(),prior_avg=values[-1],
                       best_other_avg=values[:-1].max(),rank=1+int((values[:-1]>values[-1]).sum()),
                       gap=values[-1]-values[:-1].max(),stress_lo=lo,stress_hi=hi))
    f=pd.DataFrame(output);f.to_csv(R/'phase.csv',index=False)
    pd.DataFrame(cases).to_csv(R/'phase_all.csv',index=False)
    print(f[~f.per_byte][['tag','task','top3','top3_hits','top_k_hits','global_count','share','rank','stress_lo']].round(4).to_string(index=False))
if __name__=='__main__':run()