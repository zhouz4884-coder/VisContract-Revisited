"""Reconstruct interventions and local readout summaries per image, never per head as replicate."""
from probe_summary import ci,j,R,sha
from board import cij
import pandas as pd,numpy as np,json,sys
def write(name,env,f):
    assert f.qid.is_unique and f.image.is_unique
    assert f.groupby('task').size().to_dict()=={s.split(':')[0]:int(s.split(':')[1]) for s in env['sets']}
    f.to_csv(R/(name+'_metrics.csv'),index=False)
    s=dict(input_hash=sha(R/(('SourceFixL' if name=='SourceL'and (R/'SourceFixL.json').exists()else name)+'.json')),model=env['name'],subsets={})
    for key,g in f.groupby('task'):
        vals={}
        for k in g.columns:
            if k not in ['qid','image','task']:vals[k]=ci(g[k].values)
        s['subsets'][key]=vals
    (R/(name+'_summary.json')).write_text(json.dumps(s,indent=1)+'\n')
    return s
def source(name):
    b=j(name);env=b['env'];rows=[]
    if name=='SourceFixL':
        assert len(b['items'])==83 and all(v['primary_early']==[0.,0.] and v['early']==0 for v in b['items'])
        print('largest FP cancellation',max(v['cancellation'] for v in b['items']))
        name='SourceL'
    for v in b['items']:
        assert v['ctl']==v['early']==0
        d=dict(qid=v['qid'],image=v['src'],task=v['set'],teacher=int(v['teacher_match']))
        for mode in ('kl','minus_margin'):
            s={k:np.array(t) for k,t in v[mode].items()}
            assert np.abs(s['E']-s['score']-s['att']-s['mlp']-s['norm']).max()<.0003
            assert np.abs(s['att']-.5*(s['delA']+s['noM']-s['none'])).max()<.0003
            assert np.abs(s['mlp']-.5*(s['delM']+s['noA']-s['none'])).max()<.0003
            s['att_minus_mlp']=s['att']-s['mlp']
            s['F']=s['E']-s['score']
            for k,t in s.items():d[mode+'_'+k]=float(t.mean())
        rows.append(d)
    f=pd.DataFrame(rows);flow=R/('Flow'+name[6:]+'_metrics.csv')
    if flow.exists():
        orig=pd.read_csv(flow,dtype={'qid':str})
        f.qid=f.qid.astype(str)
        assert f.qid.tolist()==orig.qid.tolist()
        f['batch_gap']=f['kl_E']-orig.interaction
    results=write(name,env,f)
    for key,v in results['subsets'].items():
        print(name,key,'E,C,A,M,N,delA,delM',*[round(v['kl_'+k][0],4)for k in ['E','score','att','mlp','norm','delA','delM']])
def post(name):
    b=j(name);env=b['env'];rows=[]
    est=env['estimators'];metrics=env['metrics']
    for v in b['items']:
        assert v['src'] not in set(env['cal'])
        s=dict(image=v['src'],task=v['set'],qid=v['qid'])
        arr=np.array(v['m'])
        assert arr.shape==(env['L'],len(est),len(metrics))
        for i,k in enumerate(est):
            for m,x in zip(metrics,arr.mean(0)[i]):s[k+'_'+m]=x
        for k,x in zip(env['diagnostics'],np.mean(v['d'],axis=0)):s[k]=x
        for k,x in zip(env['raw_mse'],np.mean(v['x'],axis=0)):s[k+'_raw_k_mse']=x
        for a,m in [('plain','mean'),('plain','uniform_minus'),('mean','taylor'),('plus','taylor'),('ls3','taylor'),
                ('opposite','taylor'),('plain','fit'),('plain','ls3'),('mean','minmax_count'),('plain','minmax_count')]:
            for y in ('kl','mass_abs','v_mse'):s[a+'-'+m+'_'+y]=s[a+'_'+y]-s[m+'_'+y]
        rows.append(s)
    f=pd.DataFrame(rows);res=write(name,env,f)
    for key,v in res['subsets'].items():print(name,key,'attention KL x1000',dict(zip(est,[round(v[k+'_kl'][0]*1000,3) for k in est])))
def aggregate():
    for pre in ('Source','Post'):
        rows=[]
        for q in sorted(R.glob(pre+'?_summary.json')):
            for key,vals in json.loads(q.read_bytes())['subsets'].items():
                d=dict(tag=q.stem[len(pre)],task=key)
                for k,v in vals.items():cij(d,k,v)
                rows.append(d)
        if rows:pd.DataFrame(rows).to_csv(R/(pre.lower()+'.csv'),index=False)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name.startswith('Source'):source(name)
        elif name.startswith('Post'):post(name)
        else:raise ValueError(name)
    aggregate()