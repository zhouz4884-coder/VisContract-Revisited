"""Compute a selection threshold using only writer calibration and physical source widths."""
from pathlib import Path
import numpy as np,sys,json,hashlib
import value_plan as vp,tight_plan as tp
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def predict(env):
    rule=env['prior'];n=len(rule['price']);s=n-1
    assert rule['sources']['global'][-1]==s and rule['shared']
    prices=rule['price'];unit=min(prices);b=[u//unit for u in prices]
    assert all(w*unit==v for w,v in zip(b,prices))
    scores=env['policy']['measures']
    def cut(val):
        return min(t for t in range(b[-1],sum(b)+1)if s in vp.allocate(val,b,t))
    w=scores['writer'];T=cut(w)
    folds=[cut(vp.select(rule,env['cal'][:j]+env['cal'][j+1:])['measures']['writer'])for j in range(12)]
    assert T-1>=b[-1] and T<=sum(b[:-1])
    opts={}
    for label,cap in [('low',T-1),('high',T)]:
        a=vp.allocate(w[:-1],b[:-1],cap-b[-1])+[s]
        c=vp.allocate(w[:-1],b[:-1],cap)
        assert vp.allocate(w,b,cap)==(a if label=='high'else c)
        diff=sum(w[i]for i in a)-sum(w[i]for i in c)
        assert (diff>0 if label=='high'else diff<0)
        opts[label]=dict(cap=cap,on=a,off=c,margin=diff,joint=vp.allocate(scores['joint'],b,cap))
    return dict(tag=rule['tag'],threshold=T,unit=unit,cost=b,source=s,loo=folds,options=opts,
        coeff=scores['joint'],global_sources=rule['sources']['global'],price=prices)
def schedule(pred,N,m):
    unit=pred['unit'];b=pred['cost'];rows={};costs={}
    for label,d in pred['options'].items():
        prefix=label+'_'
        B=sum(b)*m+(N-m)*d['cap'];costs[label]=B*unit
        for name in ('on','off','joint'):
            rows[prefix+name]=[N if j in d[name]else m for j in range(len(b))]
        rows[prefix+'even']=tp.solve(b,b,m,N,B)
        rows[prefix+'soft']=tp.solve(pred['coeff'],b,m,N,B)
        rows[prefix+'prior']=tp.solve([q*int(i in pred['global_sources'])for i,q in enumerate(b)],b,m,N,B)
        for key,z in rows.items():
            if key.startswith(prefix):assert int(np.dot(z,pred['price']))==costs[label]
    rows['full']=[N]*len(b);rows['repeat']=rows['low_on']
    return rows,costs
if __name__=='__main__':
    lock={}
    for tag in 'NMBE':
        f=Path('results')/('Price'+('Fix'if tag=='B'else '')+tag+'.json')
        z=json.loads(f.read_bytes());h=predict(z['env'])
        for N in range(240,290):
            x,y=schedule(h,N,(N+15)//16)
        lock[tag]=dict(env=z['attestation']['env'],plan=h)
        print(tag,h['threshold'],h['options'])
    base=Path('../R5/Doc_holdout')
    bundle=dict(calibrated=lock,inputs={p:digest(base/p)for p in ('doc_fresh96.zip','doc_fresh96.json')},
                script=digest(__file__),solver=digest('tight_plan.py'),policy=digest('value_plan.py'),protocol=digest('预算分界.md'))
    with open('threshold.json','x',encoding='utf8')as f:json.dump(bundle,f,ensure_ascii=False,indent=1)
    print(digest('threshold.json'))