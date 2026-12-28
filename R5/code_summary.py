"""Separates continuous calibration loss, cast first token KL, and independent generated-answer score."""
from probe_summary import j,ci,sha,R
from outcomes import answer,groups
from strict_control import gate
import pandas as pd,numpy as np,json,sys
def one(tag):
    name='Code'+tag;v=j(name);env=v['env'];tbl=env['table'];rows=[]
    fit=np.array(tbl['fit']);log=tbl['logs'];assert fit.size*4==env['table4']
    cal={key:np.array([x[key]for x in log])for key in ['zero','mean','fit','grad']}
    assert np.all(cal['fit']<=np.minimum(cal['zero'],cal['mean'])+2.1e-6)
    cal_summary={k:float(vals.mean()) for k,vals in cal.items()}
    cal_summary.update(max_grad=float(cal['grad'].max()),max_coef=float(abs(fit).max()),table4_bytes=env['table4'])
    assert len(tbl['cal'])==len(set(tbl['cal']))==12 and set(tbl['cal'])=={r['image']for r in j('Cal'+tag)['items']}
    arms=[k for k in env['arms'] if k!='copy']
    for z in v['items']:
        assert z['dup'] and z['output']['raw']==z['output']['copy']
        assert z['image'] not in tbl['cal']
        row=dict(qid=z['qid'],image=z['image'],dataset=z['set'],ordinal=z['ordinal'],first_match=int(z['first']),
                duplicate_kl=gate(z['metrics'],'raw','copy'))
        for k in arms:
            y=z['output'][k]
            row[k]=100*answer(z['qid'],y['text'])[0]
            row['kl_'+k]=z['metrics'][k]['kl'][0]
            row['trunc_'+k]=int(not y['eos'])
            row['same_'+k]=int(y['ids']==z['output']['raw']['ids'])
        rows.append(row)
    f=pd.DataFrame(rows)
    assert f.qid.is_unique and f.image.is_unique
    assert f.groupby('dataset').size().to_dict()=={s.split(':')[0]:int(s.split(':')[1])for s in env['sets']}
    f.to_csv(R/(name+'_scores.csv'),index=False)
    summary=dict(raw=sha(R/(name+'.json')),calibration=cal_summary,model=env['name'],subsets={})
    for label,h in groups(f):
        d=dict(n=len(h),first_match=int(h.first_match.sum()),max_kl_gap=float(h.duplicate_kl.max()))
        for key in arms:
            for p in ('','kl_','trunc_','same_'):d[p+key]=round(h[p+key].mean(),7)
        for k,r in [(k,'raw') for k in arms if k!='raw']+[('fit','mean'),('fit','ls3'),('taylor','mean'),('taylor','opposite'),('ls3kv','ls3'),('count','naive'),('count','fit'),('count','ls3'),('count_both','count'),('count_both','ls3kv'),('taylor','plus')]:
            if k not in arms or r not in arms:continue
            for m in ('','kl_'):
                diff=h[m+k]-h[m+r]
                key=m+k+'-'+r
                d[key],d[key+'_lo'],d[key+'_hi']=ci(diff.groupby(h.image).mean().values)
        summary['subsets'][label]=d
        print(tag,label,*(round(d[k],2)for k in arms))
    (R/(name+'_summary.json')).write_text(json.dumps(summary,indent=1)+'\n')
def pool():
    rows=[]
    for p in sorted(R.glob('Code?_summary.json')):
        z=json.loads(p.read_bytes())
        for key,stat in z['subsets'].items():rows.append(dict(tag=p.stem[4],task=key,**{'cal_'+k:v for k,v in z['calibration'].items()},**stat))
    if rows:pd.DataFrame(rows).to_csv(R/'decoder.csv',index=False)
if __name__=='__main__':
    for tag in sys.argv[1:]:one(tag)
    pool()