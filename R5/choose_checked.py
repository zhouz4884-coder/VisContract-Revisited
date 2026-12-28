"""Two endpoint contrasts; no joint interventions used to choose the proposed pair."""
from pathlib import Path
import sys,json,itertools,math,numpy as np
def rows(d):return [json.loads(p.read_bytes()) for p in sorted(Path(d).glob('i*.json'))]
def pairs(sc):
    return list(map(int,sorted(np.argsort(-np.asarray(sc),kind='stable')[:2])))
def choose(rr):
    n=sum(x.startswith('single') for x in rr[0]['scores'])
    def value(r,s):return np.mean(r['scores'][s]['kl'])
    a=np.array([[value(r,'single'+str(i))-value(r,'full') for i in range(n)] for r in rr])
    b=np.array([[value(r,'low')-value(r,'rescue'+str(i)) for i in range(n)] for r in rr])
    G=b-a
    sp=np.ptp(G,axis=1,keepdims=True)
    norms=np.divide(G-G.mean(1,keepdims=True),sp,out=np.zeros_like(G),where=sp>1e-8)
    primary=pairs(G.mean(0));last=[n-2,n-1];full=pairs(a.mean(0));recover=pairs(b.mean(0))
    scale=pairs(norms.mean(0))
    # Fixed controls independent of held-out data.
    center=[n//2-1,n//2];early=[0,1]
    opts=dict(proposed=primary,tail=last,positive=full,reverse=recover,normalized=scale,middle=center,early=early)
    return dict(n=n,pages=len(rr),a=a.mean(0).tolist(),b=b.mean(0).tolist(),c=G.mean(0).tolist(),
                c_normalized=norms.mean(0).tolist(),pairs=opts,loo=[pairs(np.delete(G,k,0).mean(0)) for k in range(len(G))])
def emit(folder):
    from hashlib import sha256
    d=Path(folder);rr=rows(d);assert len(rr)==12 and all(r['dup'] for r in rr)
    rec=choose(rr);rec['source']={p.name:sha256(p.read_bytes()).hexdigest() for p in d.glob('*.json') if p.name!='choice.json'}
    rec['code']=sha256(Path(__file__).with_name('choose.py').read_bytes()).hexdigest()
    text=json.dumps(rec,indent=1)+'\n';f=d/'choice.json'
    if f.exists():assert f.read_text()==text
    else:
        with f.open('x') as h:h.write(text)
    print(d.name,rec['pairs'],np.round(rec['c'],3))
if __name__=='__main__':
    for n in sys.argv[1:]:emit(n)
