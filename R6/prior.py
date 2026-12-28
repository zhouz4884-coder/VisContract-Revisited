"""Deterministic structural predictions locked without task outputs. Zero-based layer indices."""
from pathlib import Path
import sys,hashlib,json
MODELS={
 'G':('gemma-3-4b-it',34,6,0,1024,4,256,256),
 'H':('InternVL2-4B',32,6,0,0,32,96,96),
 'A':('CohereLabs__aya-vision-8b',32,4,0,4096,8,128,128),
 'K':('CohereLabs__North-Micro-Vision-Instruct',28,4,0,4096,8,128,128),
 'N':('google__gemma-3n-E2B-it',30,5,10,512,2,256,256),
 'M':('google__gemma-3n-E4B-it',35,5,15,512,2,256,256),
 'B':('google__gemma-4-E2B-it',35,5,20,512,1,256,512),
 'E':('google__gemma-4-E4B-it',42,6,18,512,2,256,512)}
def plan(tag):
    name,L,p,h,window,H,s,b=MODELS[tag]
    dense=list(range(p-1,L,p))
    split=L-h
    owner=list(range(split))+[split-1 if i in dense else split-2 for i in range(split,L)]
    assert len(owner)==L
    center=[i for i in dense if i>=3 and i<L-3]
    private=[i for i in center if i+3<split-(2 if h else 0)]
    reuse=[i for i in center if i-3>=split]
    middle=[k for k in center if L/4<=k+.5<3*L/4]
    assert len(private)>0 and middle
    groups={'center':center,'left':[i-1 for i in center],'right':[i+1 for i in center],
            'last':list(range(L-len(center),L)),'pre2':[i-2 for i in center],'post2':[i+2 for i in center]}
    src=[i for i in dense if i<split]
    source_set={'global':src,'previous':[i-1 for i in src],'last':list(range(split-len(src),split))}
    if b==s:source_set['equal_cost']=source_set['previous']
    else:
        assert b==2*s
        source_set['equal_cost']=sorted([a for k in src for a in (k-1,k-2)])
    sizes=[b if k in src else s for k in range(split)]
    # Effective BF16 visual K+V bytes per row; the supplied checkpoints have symmetric K and V width.
    price=[4*H*u for u in sizes]
    bill={key:sum(price[i] for i in ix) for key,ix in source_set.items()}
    assert bill['global']==bill['equal_cost']
    own_groups={k:[i for i,a in enumerate(owner)if a in own]for k,own in source_set.items()}
    contrast=dict(sharedG=[],sharedL=[])
    if h:
        contrast=dict(sharedG=[i for i,a in enumerate(owner)if a==split-1],sharedL=[i for i,a in enumerate(owner)if a in source_set['equal_cost'][-(b//s):]])
    return dict(tag=tag,repo=name,n=L,period=p,shared=h,window=window,heads=H,local_dim=s,global_dim=b,full=dense,
         private=private,reuse=reuse,middle=middle,owner=owner,groups=groups,sources=source_set,source_rows=own_groups,bill=bill,price=price,tail=contrast,
         role='ordinary_position_control' if tag=='H' else ('historical_reference'if tag=='G'else 'new_model'))
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def key_id(src,seed=0):
    return int(hashlib.sha256(('R6_mask_20261228_'+str(seed)+'_'+src).encode()).hexdigest()[:16],16)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    allplans={t:plan(t)for t in MODELS}
    for k,x in allplans.items():print(k,x['groups']['center'],x['private'],x['reuse'],x['sources']['global'],x['sources']['equal_cost'])
    lock=dict(source=digest(root/'prior.py'),protocol=digest(root/'protocol.md'),catalog=digest(root/'catalog6.json'),
        input={p.name:digest(p)for name in ['Doc_test','Chart_test']for p in (root/name).glob('*test96.*') if p.name.endswith(('96.zip','96.json'))},
        methods=allplans)
    assert len(lock['input'])==4
    with (root/'predictions.json').open('x',encoding='utf8')as f:json.dump(lock,f,indent=1)
    print(digest(root/'predictions.json'))