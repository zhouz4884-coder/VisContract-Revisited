"""Validate calibration-only pair choice and two-budget directions on new pages."""
from probe_summary import ci,sha,R,j
import numpy as np,pandas as pd,json,sys
import reversal,choose
def summarize(t):
    nm='Reverse'+t;v=j(nm);env=v['env']
    lock=reversal.choose(choose.choose(j('Cal'+t)['items']));ref=env['lock']
    assert lock['pair']==ref['pair'] and np.allclose(lock['prediction'],ref['prediction']) and lock['ks']==ref['ks']
    rows=[]
    for r in v['items']:
        assert r['duplicate']
        z=dict(dataset=r['set'],qid=r['qid'],image=r['src'],teacher_hit=int(r['matched']))
        plan,masks=reversal.plan(lock,r['src'])
        assert plan==r['windows'] and sorted(masks)==sorted(map(int,r['cost']))
        for label,w,estimate in zip(('small','large'),plan,lock['prediction']):
            a=np.array([r['cost'][str(i)] for i,h in w]);b=np.array([r['cost'][str(h)] for i,h in w])
            z[label]=(a-b).mean();z[label+'_first']=(a-b)[:,0].mean();z[label+'_win']=float(((a-b).mean(1)*np.sign(estimate)>0).mean())
            z[label+'_range']=float(np.ptp((a-b).mean(1)))
        z['slope']=z['large']-z['small']
        z['both']=int(z['small']*lock['prediction'][0]>0 and z['large']*lock['prediction'][1]>0)
        rows.append(z)
    data=pd.DataFrame(rows)
    assert data.qid.is_unique and data.image.is_unique
    assert data.groupby('dataset').size().to_dict()=={u.split(':')[0]:int(u.split(':')[1])for u in env['sets']}
    data.to_csv(R/(nm+'_metrics.csv'),index=False)
    s=dict(input_sha=sha(R/(nm+'.json')),rule=lock,subsets={})
    for key,h in data.groupby('dataset'):
        stats={k:ci(h[k].values) for k in data if k not in ('dataset','qid','image')}
        stats['n']=len(h)
        for k in ('small','large'):
            vals=h[k].values
            # Simultaneous family includes all seven frozen pairs at two budgets for the Doc arm.
            # Conservative descriptive Bonferroni intervals, bootstrapped over independent units.
            rng=np.random.default_rng(13579);samples=vals[rng.integers(len(vals),size=(50000,len(vals)))].mean(1)
            p=.025/14
            stats[k+'_family']=np.quantile(samples,[p,1-p]).tolist()
        s['subsets'][key]=stats
        print(t,lock['pair'],key,'pred',np.round(lock['prediction'],3),'observed',np.round(stats['small'],3),np.round(stats['large'],3))
    (R/(nm+'_summary.json')).write_text(json.dumps(s,indent=1)+'\n')
def board():
    rows=[]
    for f in sorted(R.glob('Reverse?_summary.json')):
        data=json.loads(f.read_bytes());u=data['rule']
        for k,v in data['subsets'].items():
            d=dict(tag=f.stem[7],task=k,k_low=u['ks'][0],k_high=u['ks'][1],i=u['pair'][0],j=u['pair'][1],flip=int(u['flip']),n=v['n'],
                forecast_s=u['prediction'][0],forecast_l=u['prediction'][1])
            for name,h in v.items():
                if name=='n':continue
                if len(h)==3:d[name],d[name+'_lo'],d[name+'_hi']=h
                else:d[name+'_lo'],d[name+'_hi']=h
            for q in ('small','large'):
                d[q+'_pass']=int(d[q+'_lo']*d['forecast_'+q[0]]>0 and d[q+'_hi']*d['forecast_'+q[0]]>0)
            rows.append(d)
    if rows:pd.DataFrame(rows).to_csv(R/'reversal.csv',index=False)
if __name__=='__main__':
    for t in sys.argv[1:]:summarize(t)
    board()