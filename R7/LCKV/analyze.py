"""Local, article-clustered verification of predeclared comparisons and follow-up controls."""
from pathlib import Path
import json,hashlib,numpy as np,pandas as pd
P=Path(__file__).resolve().parent
def read(name):return json.loads((P/name).read_bytes())
def digest(f):return hashlib.sha256((P/f).read_bytes()).hexdigest()
def run():
    a,b=read('WMain.json'),read('WProbe.json')
    assert digest('WMain.json')=='856a3c10154aee1d54132977a1b22a236409a0efc19edd594dea173edff89f47'
    assert digest('WProbe.json')=='0a49eadae900b890adb4380ce91cdbe76f3dae23ce7c54b4204b176a1dfc6d16'
    e=a['env']
    assert e['script']==digest('natural.py')==b['driver']and e['reference']==digest('lckv_ref.py')==b['ref']
    assert e['inputs']==b['inputs']==digest('wiki96.ids.json') and e['weights']==b['weights']and b['script']==digest('probe.py')
    assert e['dtype']=='torch.float32' and e['count']==len(a['samples'])==len(b['samples'])==96
    assert max(max(q['duplicate_absmax'].values())for q in a['samples'])==0
    checks=[p for w in a['checks'].values()for c in w.values()for p in c.values()]
    assert len(checks)==40
    z=max(p[k]['kl_max'] for p in checks for k in ('compact_vs_masked','masked_vs_batch'))
    assert z<1.e-6
    g=read('wiki96.ids.json')['article'];assert g==[o['article']for o in a['samples']]==[o['article']for o in b['samples']]
    j=np.unique(g,return_inverse=True)[1].reshape(-1);assert len(set(j))==60
    w=np.random.default_rng(6122811).multinomial(60,[1/60]*60,size=20000)[:,j].astype(float)
    w/=w.sum(axis=1,keepdims=True)
    tab=[]
    def add(layer,measure,x):
        lower,upper=np.quantile(w@x,[.025,.975]);tab.append(dict(mode=layer,effect=measure,delta=x.mean(),lo=lower,hi=upper,positive=int((x>0).sum())))
    for scheme in a['summary']:
        panel={k:np.array([r['results'][scheme][k][0]for r in a['samples']])for k in a['samples'][0]['results'][scheme]}
        for k in ['drop','keep']:
            for label,ids in [('terminal',[21]),('later',[17,18,19,20,21]),('earlier',list(range(5)))]:
                x=(panel[k+'16']-np.mean([panel[k+str(i)]for i in ids],axis=0))*(1 if k=='drop'else -1)
                add(scheme,k+'_'+label,x)
                saved=a['summary'][scheme]['effects'][k+'16_vs_'+label]
                assert np.allclose([tab[-1]['lo'],tab[-1]['hi']],np.array(saved['pointwise95'])[:,0])
        if scheme in ('native','native_strict_suffix'):
            keys='released'if scheme=='native'else'paper'
            y={k:np.array([r[keys][k][0]for r in b['samples']])for k in b['samples'][0][keys]}
            for orig,key in [('group','drop16'),('last','drop21'),('full','full')]:assert max(abs(panel[key]-y[orig]))<.001
            for u in ['late','strat','other','weight','near','near2']:add(scheme,u,y[u+'_group']-y[u+'_last'])
            add(scheme,'writer_only',y['single16']-y['full'])
            add(scheme,'all_users',y['group']-y['full'])
            add(scheme,'other_readers_mean',np.mean([y['single'+str(i)] for i in range(5,16)],0)-y['full'])
            for i in range(5,17):
                add(scheme,'single'+str(i),y['single'+str(i)]-y['full'])
                add(scheme,'restore'+str(i),y['group']-y['restore'+str(i)])
            add(scheme,'best_single_oracle',np.min([y['restore'+str(i)]for i in range(5,17)],0)-y['full'])
    t=pd.DataFrame(tab);t.to_csv(P/'contrasts.csv',index=False)
    print(t[(t['mode']=='native')&~t.effect.str.startswith(('restore','single'))].round(4).to_string(index=False))
    print('checked comparisons',len(checks),'max KL bound',z)
if __name__=='__main__':run()