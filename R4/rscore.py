"""Grade out of process. Input never contains targets. Group at image for paired bootstrap."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
import read_trials as old
P=here/'scores';P.mkdir(exist_ok=True)
def pathsha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def grade(key,text):
    if key.startswith('info:'):
        sys.path.insert(0,str(here.parent/'新图表样本'))
        from score_info import score_id,exact_id
        return float(score_id(key,text)),int(exact_id(key,text))
    if key.startswith('docnew:'):
        sys.path.insert(0,str(here.parent/'新文档样本'))
        from score_docnew import score_id,exact_id
        return float(score_id(key,text)),int(exact_id(key,text))
    return old.grade(key,text)
def analyze(p,name):
    z=json.loads(p.read_bytes());items=[];meta=[]
    for x in z['items']:
        meta.append({k:v for k,v in x.items() if k!='rows'})
        for r in x['rows']:
            for k,v in r['output'].items():
                a,b=grade(r['key'],v['text'])
                items.append(dict(page=x['id'],sample=r['key'],arm=k,N=x['N'],score=float(a),exact=b,
                             steps=len(v['ids'])+int(v['eos']),eos=v['eos'],address=r.get('address',{}).get(k,-1),reads=r.get('reads',{}).get(k,-1),
                             first=(v['ids'] or [-1])[0],sha=hashlib.sha256(str(v['ids']).encode()).hexdigest()))
    a=pd.DataFrame(items)
    assert not a.duplicated(['sample','arm']).any()
    s=a.groupby('arm').score.mean().mul(100).round(4).to_dict()
    a.to_csv(P/(name+'.csv'),index=False)
    out={'name':name,'inputsha':pathsha(p),'env':z['env'],'summary':s,'meta':meta,'questions':a['sample'].nunique()}
    if 'kl' in z['items'][0]['rows'][0]:
        out['readout']=[dict(rows=[dict(key=u['key'],kl=u['kl'],first_stable=u['first_stable']) for u in page['rows']]) for page in z['items']]
    (P/(name+'.json')).write_text(json.dumps(out,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
    print(name,s)
def paired(a,b,st=20261228):
    x=a.set_index('sample').sort_index();y=b.set_index('sample').sort_index()
    assert x.index.is_unique and x.index.equals(y.index) and (x.page==y.page).all()
    d=x.score-y.score;v=d.groupby(x.page).mean().values
    rr=np.random.default_rng(st).integers(len(v),size=(10000,len(v)))
    return dict(n=len(d),images=len(v),gap=round(100*float(v.mean()),4),
         ci=[round(100*float(r),4) for r in np.quantile(v[rr].mean(1),(.025,.975))],
         up=int((d>1e-8).sum()),down=int((d< -1e-8).sum()),changed=int((x.sha!=y.sha).sum()),
         first=int((x['first']!=y['first']).sum()) if 'first' in x and 'first' in y else None)
def load(*jobs):
    return pd.concat([pd.read_csv(P/(j+'.csv'),dtype={'sample':str,'page':str}) for j in jobs],ignore_index=True)
if __name__=='__main__':
    for n in sys.argv[2:]:analyze(Path(sys.argv[1])/(n+'_bundle.json'),n)
