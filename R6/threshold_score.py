"""Do not refit the boundary on these images. Score all predeclared threshold-adjacent controls."""
import numpy as np,pandas as pd,json,sys
from score import P,R,digest,get,canonical_name,put,tab
import threshold_plan as th
folder=P.parent/'R5'/'Doc_holdout'
sys.path.insert(0,str(folder))
import score_freshdoc
def analyze(tag):
    f=P/'threshold.json';lock=json.loads(f.read_bytes())
    assert digest(f)=='2a2e22e2cf61889e6d4d84a1d895c52b4308e4e22dfc90c011038f9253876d05'
    assert digest(P/'预算分界.md')==lock['protocol']and digest(P/'threshold_plan.py')==lock['script']
    assert lock['solver']==digest(P/'tight_plan.py')and lock['policy']==digest(P/'value_plan.py')
    for n,h in lock['inputs'].items():assert digest(folder/n)==h
    name='Confirm'+tag;z=get(name);h=z['env'];pr=get(canonical_name('Price',tag))
    assert h['engine']==digest(P/'engine4.py')
    assert h['script']==digest(P/'threshold_eval.py') and h['lock']==digest(f) and h['origin']==pr['attestation']['env']
    assert h['helper']==digest(P/'tight.py')and h['driver']==digest(P/'valuation.py')
    v=pr['env'];pred=lock['calibrated'][tag]['plan']
    assert h['prior']==v['prior']and th.predict(v)==pred
    ids=json.loads((folder/'doc_fresh96.json').read_bytes())
    excluded=set(q['src']for q in pr['items']+v['cal']+get('IssueB')['items'])
    assert len(ids)==len(z['items'])==96
    rec=[]
    for j,(item,actual)in enumerate(zip(ids,z['items'])):
        key=actual['qid'];q=actual['inputs']
        assert key==item['qs'][0]['id']and item['sha']==actual['src']and actual['src']not in excluded
        assert q['m']==(q['n']+15)//16 and q['length']-q['end']<65
        assert actual['index']==j and actual['duplicate']and q['length']+24<v['prior']['window']
        rows,bills=th.schedule(pred,q['n'],q['m']);assert rows==actual['rows']and actual['bill']==bills
        d=dict(tag=tag,index=j,image=item['sha'],qid=key,N=q['n'],m=q['m'],length=q['length'],dense=q['n']*sum(pred['price']),**bills)
        ob=actual['answers'];actions={}
        for k,count in rows.items():
            s=tuple(count)
            if s in actions:assert actions[s]==ob[k]
            actions[s]=ob[k]
            d[k]=100*score_freshdoc.score_id(key,ob[k]['text']);d['trunc_'+k]=int(not ob[k]['eos'])
        if actual['native']:d['same']=int(actual['native']==ob['full'])
        rec.append(d)
    u=pd.DataFrame(rec)
    assert u.image.is_unique and u.qid.is_unique and u.same.count()==8
    u.to_csv(R/(name+'_scores.csv'),index=False)
    summary=[]
    for k in ['low','high']:
        d=dict(tag=tag,level=k,threshold=pred['threshold'],cap=pred['options'][k]['cap'],pages=len(u),same=int(u.same.sum()),checked=int(u.same.count()),
            pct=100*u[k].sum()/u.dense.sum(),full=float(u.full.mean()),maxlen=int(u.length.max()))
        for opt in ('on','off','prior','even','joint','soft'):
            d[opt]=float(u[k+'_'+opt].mean());d['trunc_'+opt]=int(u['trunc_'+k+'_'+opt].sum())
        for a,b in [('on','off'),('on','even'),('on','prior'),('on','joint'),('on','soft'),('soft','prior'),('soft','even')]:
            diff=(u[k+'_'+a]-u[k+'_'+b]).values
            tab(d,a+'-'+b,diff,4)
        d['wins']=int((u[k+'_on']>u[k+'_off']).sum());d['losses']=int((u[k+'_on']<u[k+'_off']).sum())
        summary.append(d)
        print(tag,k,{x:round(d[x],2)for x in ('pct','full','on','off','on-off','on-off_family_lo','on-off_family_hi','even','joint','prior','soft','same')})
    put(name+'_summary',dict(input=digest(R/(name+'.json')),grading=digest(folder/'score_freshdoc.py'),labels=digest(folder/'doc_fresh96.labels.json'),rows=summary))
if __name__=='__main__':
    for tag in sys.argv[1:]:analyze(tag)
    data=[row for p in sorted(R.glob('Confirm?_summary.json'))for row in json.loads(p.read_bytes())['rows']]
    if data:pd.DataFrame(data).to_csv(R/'threshold.csv',index=False)