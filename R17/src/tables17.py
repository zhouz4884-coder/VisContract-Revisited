"""Build R17's fixed six-row factorial stimuli, counterfactual source routing and truth.
Indices in [0,3) are questions, [3,6) are competitors. All content is synthetic.
"""
import random,hashlib,json,sys
from itertools import permutations,product
from pathlib import Path
from collections import Counter
P=list(permutations(range(3)))
SEED=170113
LETTERS='ACEFGHIJLNOP'
OTHER='BDQSUXYZ'
def dump(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows_at(x,three,back):
    u=iter(three);b=iter(back)
    return tuple(next(u) if j in x['rows'] else next(b)for j in range(6))
def read_order(x,a):
    return rows_at(x,P[a],x['inactive'])
def write_order(x,b):
    return rows_at(x,[3+i for i in P[b]],x['remain'])
def fixorder(x,b,target,who):
    old=list(write_order(x,b))
    a=old.index(who)
    old[target],old[a]=old[a],old[target]
    return tuple(old)
def altctrl(x,b):
    base=list(write_order(x,b));j,k=[i for i in range(6)if i not in x['rows']][:2]
    base[j],base[k]=base[k],base[j];return tuple(base)
def directions(x):
    for a,b in product(range(6),repeat=2):
        rr,ww=read_order(x,a),write_order(x,b)
        pred=[ww[rr.index(i)]for i in range(3)]
        assert sorted(pred)==[3,4,5]
        assert all(pred[i]==3+P[b][P[a].index(i)] for i in range(3))
        assert [altctrl(x,b)[rr.index(i)] for i in range(3)]==pred
        for e in range(3):
            order=fixorder(x,b,rr.index(e),e)
            expect=pred[:];expect[e]=e
            assert [order[rr.index(i)]for i in range(3)]==expect
        if x.get('separate'):assert all(x['second'][rr.index(i)]!=pred[i]for i in range(3))
        yield dict(r=a,w=b,pred=pred,focus_entity=pred.index(x['focus']))
def plan(seed,n,pool=LETTERS,random_second=False):
    rng=random.Random(seed)
    design=list(product(range(4),range(3)))*(n//12)
    if n%12:design+=list(product([0,3],range(3)))[:n%12]
    assert len(design)==n
    rng.shuffle(design)
    out=[]
    for j,(start,focal)in enumerate(design):
        rand=lambda u:rng.sample(list(u),len(u))
        x=dict(pid=f'b{seed}_{j:03}',focus=3+focal,rows=list(range(start,start+3)),
               inactive=rand(range(3,6)),remain=rand(range(3)),names=rng.sample(pool,6),
               linkidx=rand(range(6)),values=rand('123456'),separate=not random_second,
               offset=1 if (j//2+j)%2==0 else -1)
        x['cluster']=x['pid']
        x['second']=rand(range(6))if random_second else list(rows_at(x,rand(range(3)),rand(range(3,6))))
        out.append(x)
    return out
def derive(src,style):
    v=dict(src)
    v['symbols']='123456' if style=='number' else ('HJLNOP' if style=='xfer' else 'KMRTVW')
    v['links']=[v['symbols'][i]for i in v['linkidx']]
    v['style']=style
    return v
def create(root):
    root=Path(root);root.mkdir(exist_ok=False,parents=True)
    cal=plan(SEED,12)
    dev=plan(SEED+1,48)+plan(SEED+3,48)
    held=plan(SEED+2,24,OTHER,True)
    design={'cal':cal,'dev':dev,'xfer':held}
    allhash={}
    for name,items in design.items():
        lines=[];labels=[];pred=[]
        for x in items:
            lines.append(dump(x))
            labels.append(dump({k:x[k] for k in ('pid','cluster','values','focus','rows','second')}))
            pred.append(dump(dict(pid=x['pid'],directions=list(directions(x)))))
        for k,data in [('facts',lines),('truth',labels),('prediction',pred)]:
            f=root/(name+'_'+k+'.jsonl');f.write_bytes(('\n'.join(data)+'\n').encode());allhash[f.name]=digest(f)
    assert len({tuple(sorted(zip(e['names'],e['values'])))for rows in design.values()for e in rows})==132
    (root/'manifest.json').write_bytes((dump(allhash)+'\n').encode())
    return allhash
if __name__=='__main__':print(create(sys.argv[1]))
