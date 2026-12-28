"""Within-batch block interaction, plus controlled substitution on common prompt."""
import sys,hashlib,json,numpy as np,pandas as pd
from pathlib import Path
from read_trials import paired,grade
t=Path(sys.argv[1]);out=Path(__file__).parent/'结果';summary={}
def sample(n):return np.random.default_rng(20261227).integers(n,size=(10000,n))
for typ,files in [('doc',['X1','X2']),('text',['X4']),('docB',['X2'])]:
    d=[];ht=[]
    for f in files:
        p=t/(f+'_bundle.json');x=json.loads(p.read_bytes());ht.append(hashlib.sha256(p.read_bytes()).hexdigest())
        for z in x['items']:
            for u in z['rows']:
                a={k:grade(u['key'],v['text'])[0] for k,v in u['output'].items()}
                b=dict(image=z['id'],qid=u['key'],**a)
                for prefix in ('','p','d'):
                    b[prefix+'effect']=a[prefix+'10']+a[prefix+'01']-a['11']-a[prefix+'00']
                for field in ['kl','margin','fixed']:
                    if field in u:
                        y=u[field];b[field]=y['10']+y['01']-y['11']-y['00']
                b['strict']=int(all(a[k]==1 for k in ('11','01','10')) and a['00']==0)
                d.append(b)
    a=pd.DataFrame(d);a.to_csv(out/f'cross_{typ}.csv',index=False)
    mean=a.groupby('image').mean(numeric_only=True);s=sample(len(mean));rep=dict(sha=ht,n=len(a),images=len(mean),strict=int(a.strict.sum()))
    for k in mean:
        if k=='strict' or np.any(mean[k].isnull()):continue
        rep[k]=paired(mean[k].values,s)
        if k in ('kl','margin','fixed'):rep[k]=[round(v/100,5) for v in rep[k]]
    summary['cross_'+typ]=rep
    print(typ,rep['effect'],rep.get('fixed'),rep['strict'],rep['kl'])
for typ,files in [('doc',['Zd','Ze']),('text',['Zt'])]:
    d=[];ht=[]
    for f in files:
        p=t/(f+'_bundle.json');x=json.loads(p.read_bytes());ht.append(hashlib.sha256(p.read_bytes()).hexdigest())
        for z in x['items']:
            for u in z['rows']:
                y=u['fixed']
                effect=y['10']+y['01']-y['11']-y['00']
                cond=y['01']-y['C'];rem=y['C']-y['00']-y['11']+y['10']
                assert abs(effect-cond-rem)<1e-7
                assert y['01']==y['self01'] and y['11']==y['self11']
                d.append(dict(image=z['id'],qid=u['key'],effect=effect,adapt=cond,remaining=rem,shift=y['01']-y['shift'],reverse=y['reverse']-y['11'],
                             nativeKL=u['kl']['01'],swapKL=u['kl']['C'],KLdiff=u['kl']['C']-u['kl']['01'],correctedKL=u['kl']['10'],**{'margin_'+k:v for k,v in y.items()}))
    a=pd.DataFrame(d);a.to_csv(out/f'patch_{typ}.csv',index=False)
    mean=a.groupby('image').mean(numeric_only=True);s=sample(len(mean));rep=dict(sha=ht,n=len(a),images=len(mean))
    for k in mean:rep[k]=[round(x/100,5) for x in paired(mean[k].values,s)]
    summary['patch_'+typ]=rep
    print(typ,{k:rep[k] for k in ('effect','adapt','remaining','shift','reverse','KLdiff')})
(out/'交互统计.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
