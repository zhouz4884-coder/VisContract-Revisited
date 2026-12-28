"""Full precision mediation split evaluated one layer at a time. No cross-layer path is reset."""
import json,sys,pandas as pd,numpy as np
from probe_summary import j,ci,R,sha
from board import cij
def main(name):
    v=j(name);other=j('SingleG');rows=[];ctrl=[]
    assert len(v['items'])==len(other['items'])==96
    for sample,raw in zip(v['items'],other['items']):
        assert sample['qid']==raw['qid'] and sample['src']==raw['src']
        for key,y in sample['layers'].items():
            u=np.asarray(y['check'])
            assert u[0]==0 and u[7]==0 and u[1:3].max()<.0001
            ctrl.append(u[1:3].max())
            k=int(key);drop,mass,within=[np.mean(y[z])for z in ['drop','mass','within']]
            a=.5*(drop+mass-within);b=.5*(drop+within-mass)
            assert abs(drop-a-b)<1e-6
            prev=np.mean(raw['cost']['bf16'][key]['kl'])
            rows.append(dict(qid=sample['qid'],image=sample['src'],layer=k,condition='global' if k in v['env']['groups'][0]else 'local',
                alpha=u[3],after=u[4],abs_move=u[5],log_z=u[6],mask_err_mean=(u[8]+u[9])/2,mask_err_max=max(u[10:12]),kl=drop,mass_only=mass,within_only=within,
                mass=a,within=b,within_minus_mass=b-a,nonadd=drop-mass-within,other_batch=prev,batch_gap=drop-prev))
    f=pd.DataFrame(rows);f.to_csv(R/(name+'_metrics.csv'),index=False)
    data=[]
    def add(k,g):
        y=g.groupby('image').mean(numeric_only=True);assert len(y)==96
        r=dict(label=k,n=len(y))
        for col in y:
            if col!='layer':cij(r,col,ci(y[col].values))
        data.append(r)
    for i,g in f.groupby('layer'):add(str(i),g)
    for label,g in f.groupby('condition'):add(label,g)
    for label,seq in [('global_mid',[17,23]),('local_mid',[19,21]),('global_outer',[5,11,29])]:add(label,f[f.layer.isin(seq)])
    g=f[f.condition=='global'].groupby('image').mean(numeric_only=True)-f[f.condition=='local'].groupby('image').mean(numeric_only=True)
    add('gap',g.reset_index())
    d=pd.DataFrame(data);d.to_csv(R/'route.csv',index=False)
    (R/(name+'_summary.json')).write_text(json.dumps(dict(raw=sha(R/(name+'.json')),max_error=float(max(ctrl)),rows=data),indent=1)+'\n')
    print(d[['label','alpha','abs_move','kl','mass','within','within_minus_mass_low','within_minus_mass_high','batch_gap']].round(4).to_string(index=False))
if __name__=='__main__':main(sys.argv[1])