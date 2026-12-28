from pathlib import Path
import sys,json,zipfile,hashlib,csv
import numpy as np
P=Path(__file__).resolve().parent;old=P.parent/'旧课题再选题/机会验证'
sys.path.insert(0,str(old));sys.path.insert(0,str(P/'第二任务'))
from prepare_v5 import items
from prepare_v2 import entries
from score_vision import score
doc={z['sample_id']:z for z in entries('validation')}
def grade(q,pred):
    if q.startswith('textvqa:'):
        from score_textvqa import score_id,labels
        if q not in labels():from score_confirm96 import score_id
        return float(score_id(q,pred)),None
    return score(pred,doc[q]['answers'])
def paired(v,x):
    a=np.array(v);return [round(100*float(z),4) for z in (a.mean(),*np.quantile(a[x].mean(1),(.025,.975)))]
def analyze(raw,name):
    st=json.loads(raw.read_text('utf8'));rows=[];by={};stats={};delta={}
    meta=[];keys=set()
    for z in st['items']:
        for row in z['rows']:
            assert row['key'] not in keys;keys.add(row['key'])
            for k,v in row['output'].items():
                s,e=grade(row['key'],v['text'])
                rec=dict(sample=row['key'],page=z['id'],policy=k,score=s,exact=e,tokens=len(v['ids']),eos=v['eos'],reads=row.get('reads',{}).get(k,-1),N=z['N'],
                      sha=hashlib.sha256(str(v['ids']).encode()).hexdigest())
                by.setdefault(k,[]).append(rec)
                rows.append(rec)
        meta.append({k:v for k,v in z.items() if k!='rows'})
    groups=len(meta);idx=np.random.default_rng(20261227).integers(groups,size=(10000,groups))
    for arm,data in by.items():
        def vec(k):return np.asarray([x[k] for x in by[arm]])
        s=vec('score')
        stats[arm]=dict(mean=round(100*s.mean(),4),exact=None if data[0]['exact'] is None else int(vec('exact').sum()),
           truncated=int((~vec('eos')).sum()),logical_fraction=round(float((vec('reads')/(vec('N')*meta[0].get('logical_layers',28))).mean()),5))
        delta[arm]={}
        for alt,ref in by.items():
            diff=s-np.array([x['score'] for x in ref])
            delta[arm][alt]=dict(interval=paired(diff.reshape(groups,-1).mean(-1),idx),improve=int((diff>0).sum()),harm=int((diff<0).sum()),changed=sum(x['sha']!=y['sha'] for x,y in zip(data,ref)))
    summary=dict(job=name,env=st['env'],pages=len(meta),queries=len(keys),statistics=stats,delta=delta,files=meta,raw_sha=hashlib.sha256(raw.read_bytes()).hexdigest())
    out=P/'结果';out.mkdir(exist_ok=True)
    (out/(name+'.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
    print(name,len(keys),{k:(float(z['mean']),z['exact'],z['truncated']) for k,z in stats.items()})
if __name__=='__main__':
    for name in sys.argv[2:]:analyze(Path(sys.argv[1])/(name+'_bundle.json'),name)
