"""R16 synthetic fact blocks and rendering. Only writes a fresh local folder.
No real data, local model, external service, or held-out file is accessed.
Use Python 3.10+, preferably pin the exact interpreter before freezing the manifest.
"""
import argparse, hashlib, itertools, json, random
from pathlib import Path
from collections import Counter

VERSION = 'R16-1'
SEED = 16061437
SPLITS = {'cal':24, 'dev':192, 'xfer':96}
# No entity overlaps K,M,R,T or the other entity splits.
POOLS = {'cal':'ABCD', 'dev':'EFGHIJLNOP', 'xfer':'QSUVWXYZ'}
VOCABS = {'number':'1234', 'letter':'KMRT'}
VALUES = '5678'


def swapped(a,i,j):
    a=list(a)
    a[i],a[j]=a[j],a[i]
    return ''.join(a)


def fmt(block, label, s, t):
    """Physical rows are always fixed. s,t in {1,-1}. First swap is a mirror donor."""
    r,u=block['focus']
    people, values=block['people'],block['values']
    left=''.join(VOCABS[label][j] for j in block['order'])
    right=left
    if block['swap_controls']:
        m,n=[i for i in range(4) if i not in (r,u)]
        right=swapped(right,m,n)
    if s==-1: left=swapped(left,r,u)
    if t==-1: right=swapped(right,r,u)
    p=''.join(f'Box {x} belongs to {y}.\n' for x,y in zip(left,people))
    v=''.join(f'Box {x} has code {y}.\n' for x,y in zip(right,values))
    # Fix question order within a prefix independently of physical placement.
    names=sorted(people)
    q=[f'What is the code of the box belonging to {e}?' for e in names]
    truth=[values[right.index(left[people.index(e)])] for e in names]
    target=[names.index(people[r]),names.index(people[u])]
    key=f"{block['parent']}_{label}_{'p' if s==1 else 'm'}{'p' if t==1 else 'm'}"
    key=hashlib.sha256((VERSION+key).encode()).hexdigest()[:24]
    inputs=dict(id=key,parent=block['parent'],vocab=label,first=p,second=v,
                questions=q,focus_rows=[r,u],focus_questions=target)
    answers=dict(id=key,truth=truth,sign=s*t,s=s,t=t,
                 control_swap=block['swap_controls'])
    return inputs,answers


def generate():
    rand=random.Random(SEED)
    used=set()
    for split,n in SPLITS.items():
        plan=list(itertools.product(itertools.combinations(range(4),2),(False,True)))*(n//12)
        assert len(plan)==n
        rand.shuffle(plan)
        for ix,(focus,other) in enumerate(plan):
            for _ in range(10000):
                people=''.join(rand.sample(POOLS[split],4))
                values=''.join(rand.sample(VALUES,4))
                # Exclude exact repeats of person/value rows, even with new markers.
                # For DEV/XFER also exclude repeats of both final factual mappings.
                fact=tuple(sorted(zip(people,values)))
                alt=tuple(sorted(zip(people,swapped(values,*focus))))
                if other:
                    non=[k for k in range(4) if k not in focus]
                    vv=swapped(values,*non)
                    fact=tuple(sorted(zip(people,vv)))
                    alt=tuple(sorted(zip(people,swapped(vv,*focus))))
                if (people,values) in used:continue
                if split!='cal' and (fact in used or alt in used):continue
                used.update([(people,values),fact,alt])
                break
            else:
                raise ValueError("unable to construct distinct blocks")
            yield dict(parent=f'{split}_{ix:04}',people=people,values=values,focus=focus,
                       swap_controls=other,order=rand.sample(range(4),4))


def render(block):
    rows=[]
    r,u=block['focus']
    for v in VOCABS:
        cells=[fmt(block,v,s,t) for s,t in itertools.product([1,-1],repeat=2)]
        y=[ans['truth'] for inp,ans in cells]
        assert y[0]==y[3] and y[1]==y[2]
        assert all(sorted(a)==list(VALUES) for a in y)
        assert [i for i in range(4) if y[0][i]!=y[1][i]]==sorted(cells[0][0]['focus_questions'])
        for inp,ans in cells:
            expected=[block['values'][i] for i in (r,u)]
            if ans['sign']==-1:expected.reverse()
            assert [ans['truth'][i] for i in inp['focus_questions']]==expected
        rows.extend(cells)
    for a,b in zip(rows[:4],rows[4:]):
        assert a[1]['truth']==b[1]['truth']
    return rows


def build(path):
    path.mkdir(parents=True,exist_ok=False)
    blocks=list(generate())
    out=dict(version=VERSION,seed=SEED,split_counts=SPLITS,files={})
    for split in SPLITS:
        bs=[b for b in blocks if b['parent'].startswith(split+'_')]
        assert len(bs)==SPLITS[split]
        cs=Counter((b['focus'],b['swap_controls']) for b in bs)
        assert len(cs)==12 and min(cs.values())==max(cs.values())
        rows=[r for b in bs for r in render(b)]
        rows.sort(key=lambda item:item[0]['id'])
        assert len(set(a['id'] for a,y in rows))==len(rows)
        for k,records in [('inputs',[a for a,y in rows]),('truth',[y for a,y in rows])]:
            f=path/f'{split}_{k}.jsonl'
            content=''.join(json.dumps(x,sort_keys=True,ensure_ascii=False)+'\n' for x in records).encode()
            with f.open('xb') as fp:fp.write(content)
            out['files'][f.name]=dict(n=len(records),sha256=hashlib.sha256(content).hexdigest())
    with (path/'manifest.json').open('x',encoding='utf8') as fp:
        json.dump(out,fp,sort_keys=True,indent=2)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    print(json.dumps(build(args.folder),indent=2))
