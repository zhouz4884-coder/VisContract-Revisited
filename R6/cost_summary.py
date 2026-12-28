"""Source-constrained comparisons and task impact. All costs exclude common text and non-persistent work memory."""
from pathlib import Path
import sys,json,pandas as pd,numpy as np
from score import canonical_name,get,put,digest,tab,grade,P,R,LOCK,bounds
import value_plan
def audit(name):
    a=get(name);assert len(a['items'])==8
    assert max(r['suffix_error']for r in a['items'])==0
    rows=[]
    for method in ('high','drop','global','equal'):
        x=[u['tests'][method]for u in a['items']]
        for op in ['direct','compact']:
            if op not in x[0]:continue
            rows.append(dict(tag=a['env']['key'],layout=method,control=op,matched=sum(t[op]['same']for t in x),
                     n=len(x),mean_kl=float(np.mean([t[op]['kl'] for t in x])),max_kl=max(t[op]['kl']for t in x)))
    assert all(t['tests']['global']['bytes']==t['tests']['equal']['bytes'] for t in a['items'])
    put(name+'_summary',dict(hash=digest(R/(name+'.json')),audit=rows))
    print(name,[(r['layout'],r['control'],r['matched'],round(r['max_kl'],4))for r in rows])
def price(name):
    a=get(name);env=a['env'];r=env['prior'];tag=r['tag']
    assert env['algorithm']==digest(P/'value_plan.py')
    assert env['policy']==value_plan.select(r,env['cal']) and r==LOCK['methods'][tag]
    assert len(a['items'])==192 and len(env['cal'])==12
    cal_images={x['src']for x in env['cal']};rows=[]
    for e in a['items']:
        z=e['answers'];u=e['inputs'];length,bill=value_plan.costs(r,env['policy'],u['n'],u['m'])
        assert e['bill']==bill and e['src']not in cal_images and e['dup'] and z['structural']==z['reference']
        t=dict(qid=e['qid'],image=e['src'],task=e['set'],ordinal=e['index'],N=u['n'],cap=bill['structural'],dense=bill['full'])
        for key,y in z.items():
            t[key]=grade(e['qid'],y['text']);t['kl_'+key]=e['first'][key];t['trunc_'+key]=int(not y['eos'])
        rows.append(t)
    f=pd.DataFrame(rows)
    assert f.image.is_unique and f.qid.is_unique
    f.to_csv(R/(name+'_scores.csv'),index=False)
    metrics=[]
    for task,v in f.groupby('task'):
        assert len(v)==96
        stats=dict(tag=tag,task=task,pages=len(v),ratio=100*float(v.cap.sum()/v.dense.sum()))
        for k in z:
            stats[k]=float(v[k].mean());stats['kl_'+k]=float(v['kl_'+k].mean());stats['trunc_'+k]=int(v['trunc_'+k].sum())
        for i,h in [('structural',u)for u in z if u not in ('structural','reference')]+[('joint',k)for k in ['read','writer','readers','even_ind','mass','var']]:
            tab(stats,i+'-'+h,(v[i]-v[h]).values,12)
        metrics.append(stats)
        print(name,task,*[str(k)+'='+str(round(stats[k],2))for k in ['ratio','full','even','even_ind','local','structural','exchange','mass','read','writer','joint']])
    n=len(r['price']);policy=env['policy']
    selected=[]
    for j in range(n):
        record=dict(tag=tag,owner=j,kind='ordinary' if tag=='H'else 'global' if j in r['full'] else 'local',price=r['price'][j],
            **{k:v[j]for k,v in policy['measures'].items()},**{'chosen_'+k:int(j in v)for k,v in policy['sets'].items()})
        selected.append(record)
    put(name+'_summary',dict(hash=digest(R/(name+'.json')),performance=metrics,selected=selected))
def pool():
    for label,field in [('Price','performance'),('Price','selected'),('Audit','audit')]:
        values=[]
        for tag in 'GHKANMBE':
            f=R/(canonical_name(label,tag,'_summary')+'.json')
            if f.exists():values+=json.loads(f.read_bytes())[field]
        if values:pd.DataFrame(values).to_csv(R/(field+'.csv'),index=False)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name.startswith('Audit'):audit(name)
        if name.startswith('Price'):price(name)
    pool()