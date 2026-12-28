"""Check every row budget against the frozen source widths and independently rescore generated sequences."""
from score import get,R,P,digest,grade,put,canonical_name,tab
import tight_plan
import numpy as np,pandas as pd,sys,json
def check(tag):
    name='Tight'+tag
    z=get(name);env=z['env'];prior=get(canonical_name('Price',tag));meta=env['prior'];v=prior['env']
    assert env['origin']==prior['attestation']['env']and env['protocol']==digest(P/'紧预算.md')
    assert env['algorithm']==digest(P/'tight_plan.py') and env['script']==digest(P/'tight.py')
    assert v['prior']==meta and env['helper']==digest(P/'valuation.py')
    prices=meta['price']
    assert len(z['items'])==len(prior['items'])==192
    records=[];rows=[];known={}
    for e,r in zip(z['items'],prior['items']):
        for k in ('qid','src','index','set','inputs'):assert r[k]==e[k],k
        assert e['duplicate'] and e['answers']['repeat']==e['answers']['tight_struct']
        N,m=e['inputs']['n'],e['inputs']['m']
        if N not in known:
            known[N]=tight_plan.schedule(meta,v['policy']['measures'],N,m)
            for key,counts in known[N][0].items():
                rows.append(dict(tag=tag,N=N,m=m,name=key,price=int(np.dot(counts,prices)),ratios=100*np.dot(counts,prices)/(N*sum(prices)),
                        counts=' '.join(map(str,counts)),at_last=counts[-1]))
        x,b=known[N];assert x==e['rows']and b==e['bill']and b['base']==r['bill']['structural']
        for nm,c in x.items():
            if nm!='full':assert np.dot(c,prices)==b['tight' if (nm.startswith('tight_') or nm=='repeat') else 'base']
        a=e['answers'];key=e['qid'];assert set(x)==set(a)
        d=dict(tag=tag,task=e['set'],image=e['src'],qid=key,N=N,dense=sum(prices)*N,**b,
          same_struct=int(a['common_struct']==r['answers']['structural']),same_swap=int(a['common_swap']==r['answers']['exchange']))
        for k,q in a.items():d[k]=grade(key,q['text']);d['cut_'+k]=int(not q['eos'])
        records.append(d)
    f=pd.DataFrame(records);assert f.image.is_unique and f.qid.is_unique
    f.to_csv(R/(name+'_scores.csv'),index=False);pd.DataFrame(rows).to_csv(R/(name+'_choices.csv'),index=False)
    summaries=[]
    for task,h in f.groupby('task'):
        d=dict(tag=tag,task=task,images=len(h),same_struct=int(h.same_struct.sum()),same_swap=int(h.same_swap.sum()))
        for k in a:d[k]=float(h[k].mean());d['cut_'+k]=int(h['cut_'+k].sum())
        for mode in ['tight','base']:
            d[mode+'_pct']=100*h[mode].sum()/h.dense.sum()
            for base in ('swap','even','fan','writer','sumread','joint'):
                key=mode+'_'+base
                tab(d,mode+'_vs_'+base,(h[mode+'_struct']-h[key]).values,6)
            tab(d,mode+'_joint_writer',(h[mode+'_joint']-h[mode+'_writer']).values,6)
            tab(d,mode+'_joint_sum',(h[mode+'_joint']-h[mode+'_sumread']).values,6)
        tab(d,'ind_change',(h.base_struct-h.common_struct).values,6)
        tab(d,'source_by_support',((h.base_struct-h.base_swap)-(h.common_struct-h.common_swap)).values,6)
        summaries.append(d);print(tag,task,{k:round(d[k],2)for k in ('full','tight_pct','tight_even','tight_struct','tight_fan','tight_writer','tight_sumread','tight_joint','base_struct','base_swap','base_joint')})
    put(name+'_summary',dict(rows=summaries))
if __name__=='__main__':
    for tag in sys.argv[1:]:check(tag)
    data=[r for p in sorted(R.glob('Tight?_summary.json'))for r in json.loads(p.read_bytes())['rows']]
    if data:pd.DataFrame(data).to_csv(R/'tight.csv',index=False)