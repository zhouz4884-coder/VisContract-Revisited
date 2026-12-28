"""Cost and score of post-normalization hard-label calibration. This is an adaptation, not an authors' number."""
from pathlib import Path
from score import canonical_name,P,R,get,put,tab,digest,grade
import value_plan as vp
import numpy as np,pandas as pd,json,sys
def analyze(tag):
    name='Head'+tag;v=get(name);env=v['env'];p=get(canonical_name('Price',tag));m=env['prior'];head=m['heads']
    assert env['origin']==p['attestation']['env']
    assert [w['src']for w in env['cal']]==[w['src']for w in p['env']['cal']]
    a=np.asarray([u['grad']for u in env['cal']])
    assert a.shape==(12,m['n'],head)and np.isfinite(a).all()
    count=len(m['price']);ind=np.asarray(m['owner'])
    score={'group_writer':np.abs(a[:,:count]).mean(0),'group_abs':np.stack([np.abs(a[:,ind==i]).sum(1).mean(0)for i in range(count)]),
            'group_joint':np.stack([np.abs(a[:,ind==i].sum(1)).mean(0)for i in range(count)])}
    unit=a/np.maximum(1.e-12,np.abs(a).sum((1,2),keepdims=True))
    score['norm']=np.stack([np.abs(unit[:,ind==i].sum(1)).mean(0) for i in range(count)])
    per=np.repeat(np.asarray(m['price'])//head,head).tolist()
    cap=m['bill']['global'];pol=env['policies']
    for nm,z in pol.items():
        assert len(set(z))==len(z) and sum(per[i]for i in z)==cap
        if nm in score:assert vp.allocate(score[nm].reshape(-1),per,cap)==z
    assert len(v['items'])==len(p['items'])==192
    rows=[]
    for x,o in zip(v['items'],p['items']):
        assert x['src']==o['src'] and x['qid']==o['qid'] and x['dup']
        assert x['answers']['structural']==x['answers']['duplicate']
        rec=dict(image=x['src'],qid=x['qid'],task=x['set'],drift=int(x['answers']['structural']!=o['answers']['structural']))
        for k,y in x['answers'].items():rec[k]=grade(x['qid'],y['text'])
        rows.append(rec)
    f=pd.DataFrame(rows);assert f.qid.is_unique and f.image.is_unique
    f.to_csv(R/(name+'_scores.csv'),index=False)
    results=[]
    for label,g in f.groupby('task'):
        d=dict(tag=tag,task=label,images=len(g),different_batch=int(g.drift.sum()))
        for k in ['full','even']+list(pol):
            d[k]=float(g[k].mean())
            if k in pol:
                d[k+'_overlap']=sum(per[j]for j in set(pol[k])&set(pol['structural']))/cap
            if k!='structural':tab(d,'structural-'+k,(g.structural-g[k]).values,12)
        results.append(d)
        print(tag,label,{k:round(d[k],3)for k in ['full','structural','local','source_kl','group_abs','group_joint','group_writer','by_layer','even','group_abs_overlap','group_joint_overlap','norm']})
    put(name+'_summary',dict(rows=results,sha=digest(R/(name+'.json'))))
if __name__=='__main__':
    for k in sys.argv[1:]:analyze(k)
    data=[r for p in sorted(R.glob('Head?_summary.json'))for r in json.loads(p.read_bytes())['rows']]
    if data:pd.DataFrame(data).to_csv(R/'group_controls.csv',index=False)
