"""Input eligibility and locked study design; no model outputs are needed."""
from tables17 import *
def read(file):return [json.loads(s)for s in Path(file).read_text().splitlines()]
def sample(rows,count=2):
    keys={}
    for x in rows:
        g=(tuple(x['rows']),x['focus'])
        keys.setdefault(g,[])
        if len(keys[g])<count:keys[g].append(x)
    return sorted(sum(keys.values(),[]),key=lambda x:x['pid'])
def apply(src,j):
    x=dict(src)
    x['pid']=src['id'];x['names']=x.pop('entities')
    x['focus']=3+j%3;x['rows']=list(range((j//3)%4,(j//3)%4+3))
    rng=random.Random(170041+j)
    x['inactive']=rng.sample(range(3,6),3);x['remain']=rng.sample(range(3),3)
    x['second']=list(rows_at(x,rng.sample(range(3),3),rng.sample(range(3,6),3)))
    x['style']='natural';x['separate']=True
    return x
def inputs(style):
    if style=='natural':
        data=read('private/natural/panels.jsonl')
        return [apply(x,j)for j,x in enumerate(data)]
    split='xfer' if style=='xfer' else 'dev'
    facts=read('input_b/'+split+'_facts.jsonl')
    if style in ('number','image','offset','offset_same','boxquery','blank','symbolcontrol'):
        facts=sample(facts)
    if style=='deep':facts=sample(facts,4)
    return [derive(x,'letter' if style in ('deep','symbolcontrol')else style)for x in facts]
def prepare():
    w=Path('formal')
    for name in ('letter','number','image','blank','boxquery','xfer','offset','offset_same','deep','natural'):
        items=inputs(name)
        t=[];p=[]
        for x in items:
            t.append({k:x[k] for k in ('pid','values','focus','rows','second','cluster')})
            if name=='offset':t[-1]['offset']=x['offset']
            p.append(dict(pid=x['pid'],source_sha=hashlib.sha256(dump(x).encode()).hexdigest(),directions=list(directions(x))))
        for key,lines in [('truth',t),('prediction',p)]:
            with (w/(name+'_'+key+'.jsonl')).open('xb')as f:f.write((''.join(dump(u)+'\n'for u in lines)).encode())
if __name__=='__main__':prepare()
