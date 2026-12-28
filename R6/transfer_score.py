"""Held-out inference, source-level row recheck and independent grade accounting."""
import json,sys,math,zipfile
import numpy as np,pandas as pd
from score import P,R,digest,get,put,canonical_name,tab
import threshold_plan as th,transfer_plan as tp
d=P.parent/'R5'/'Doc_holdout';c=P.parent/'R5'/'ChartQA_holdout'
sys.path[:0]=[str(d),str(c)]
import score_freshdoc,score_fresh
def check(tag):
    f=P/'transfer_lock.json'
    assert digest(f)=='3f19bf4c7baf3a62dba2f4fbb4329febc5cf4c5c8d07b282cab548d70d84ded2'
    lock=json.loads(f.read_bytes());ref=get(canonical_name('Price',tag));r=ref['env']
    assert digest(P/'迁移确认.md')==lock['protocol']and digest(P/'transfer_plan.py')==lock['source']
    for n,h in lock['inputs'].items():assert digest((c if n.startswith('chart')else d)/n)==h
    name='General'+tag;z=get(name);h=z['env']
    assert h['lock']==digest(f) and h['origin']==ref['attestation']['env']==lock['env'][tag]
    for k,b in {'engine':'engine4','algorithm':'transfer_plan','helper':'tight','driver':'valuation','script':'transfer_eval','shared_helper':'threshold_plan'}.items():
        assert h[k]==digest(P/(b+'.py'))
    assert lock['solver']==digest(P/'tight_plan.py')
    assert h['prior']==r['prior']
    v=r['prior'];price=v['price'];g=v['sources']['global'];jv=r['policy']['measures']
    old={t['src'] for t in ref['items']+r['cal']};ids=[]
    for folder,key,start,task in [(d,'doc_fresh96',0,'first'),(c,'chart_fresh192',96,'pics')]:
        info=json.loads((folder/(key+'.json')).read_bytes())
        with zipfile.ZipFile(folder/(key+'.zip'))as file:pixels=json.loads(file.read('index.json'))
        for i in range(start,start+96):
            u=info[i];img=pixels[u['index']];assert img['id']==u['id']and len(u['qs'])==1
            ids.append((task,i,img['sha'],u['qs'][0]['id']))
    assert len(ids)==len(z['items'])==192
    summary=[];output=[];known={};layout=[]
    for (t,ix,img,key),q in zip(ids,z['items']):
        assert (t,ix,img,key)==(q['task'],q['index'],q['src'],q['qid'])and img not in old and q['duplicate']
        a=q['inputs'];N,m=a['n'],a['m']
        assert m==math.ceil(N/16) and a['length']+24<v['window']and a['length']-a['end']<65
        if N not in known:
            known[N]=tp.choices(v,jv,N,m)
            for k,x in known[N][0].items():
                layout.append(dict(tag=tag,N=N,name=k,allocation=' '.join(map(str,x)),last=x[-1],previous=x[g[-2]]))
        assigns,fee=known[N];assert q['bill']==fee
        expected=dict(assigns)
        if tag=='B' and t=='first':
            alt,bc=th.schedule(th.predict(r),N,m)
            for side in ('low','high'):
                orig=alt[side+'_prior'];expected[side+'_index']=orig
                b=q['rows'][side+'_balanced'];w=[b[i]for i in range(len(b))if i not in g]
                assert all(b[j]==N for j in g)and max(w)-min(w)<=1 and min(w)>=m
                assert sum(x*y for x,y in zip(b,price))==bc[side]
                expected[side+'_balanced']=b
        assert q['rows']==expected and set(expected)==set(q['answers'])
        score=score_freshdoc.score_id if t=='first'else score_fresh.score_id
        row=dict(tag=tag,task='doc'if t=='first'else 'chart',image=img,qid=key,N=N,m=m,suffix=a['length']-a['end'],
              bill=fee,dense=N*sum(price),same_last=int(assigns['linear']==assigns['last']))
        seen={}
        for k,arr in expected.items():
            s=tuple(arr);ob=q['answers'][k]
            if s in seen:assert seen[s]==ob
            if k in assigns and k!='full':assert sum(x*y for x,y in zip(arr,price))==fee
            seen[s]=ob
            row[k]=100*score(key,ob['text']);row['trunc_'+k]=int(not ob['eos'])
        if q['native']:row['native_match']=int(q['native']==q['answers']['full'])
        output.append(row)
    u=pd.DataFrame(output);assert u.image.is_unique and u.qid.is_unique
    u.to_csv(R/(name+'_scores.csv'),index=False);pd.DataFrame(layout).to_csv(R/(name+'_choices.csv'),index=False)
    for task,x in u.groupby('task'):
        assert len(x)==96 and x.native_match.count()==8
        res=dict(tag=tag,task=task,pct=100*x.bill.sum()/x.dense.sum(),same_last=int(x.same_last.sum()),checked=int(x.native_match.count()),
          native_agree=int(x.native_match.sum()),suffix_max=int(x.suffix.max()))
        for k in assigns:
            res[k]=float(x[k].mean());res['trunc_'+k]=int(x['trunc_'+k].sum())
        for left,right in [('reader','equal'),('reader','previous'),('reader','linear'),('reader','last'),('reader','back'),
            ('reader','joint'),('reader','uniform'),('reader','ungated'),('reader','sumread'),('last','equal'),('back','equal'),
            ('last','back'),('last','joint'),('back','joint'),('joint','equal'),('joint','sumread')]:
            tab(res,left+'-'+right,(x[left]-x[right]).values,4)
        if tag=='B' and task=='doc':
            for side in ('low','high'):
                a=x[side+'_balanced'];b=x[side+'_index']
                tab(res,side+'_leftover',(a-b).values,2)
                res[side+'_balanced']=float(a.mean());res[side+'_index']=float(b.mean())
        summary.append(res)
        print(tag,task,{k:round(res[k],2)for k in ('pct','full','reader','equal','previous','last','back','joint','reader-equal_family_lo','reader-equal_family_hi','native_agree')})
    put(name+'_summary',dict(input=digest(R/(name+'.json')),rows=summary))
if __name__=='__main__':
    for tag in sys.argv[1:]:check(tag)
    data=[i for p in sorted(R.glob('General?_summary.json'))for i in json.loads(p.read_bytes())['rows']]
    if data:pd.DataFrame(data).to_csv(R/'transfer.csv',index=False)