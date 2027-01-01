"""Exploratory text probe; separate from R15 and formal R16. Reproduce with python -B relay.py [--fetch] > out.json
Python 3.13.5, CPU, torch 2.11.0, transformers 5.4.0, tokenizers 0.22.2.
Fixed synthetic input only. Weights outside the repository. No remote code.
"""
from pathlib import Path
import hashlib
MODEL='Qwen/Qwen2.5-0.5B-Instruct'
CACHE=Path.home()/'.cache'/'viscontract_text'/MODEL
pins={'config.json':'18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45',
'model.safetensors':'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe',
'tokenizer.json':'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539',
'tokenizer_config.json':'5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583'}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def download():
    import requests, concurrent.futures, uuid
    CACHE.mkdir(parents=True,exist_ok=True)
    def fetch(k):
        p=CACHE/k
        if p.is_file():
            assert sha(p)==pins[k],k
            return
        tmp=CACHE/(k+'.part-'+uuid.uuid4().hex)
        for url in ('https://modelscope.cn/models/'+MODEL+'/resolve/master/'+k,
                    'https://huggingface.co/'+MODEL+'/resolve/7ae557604adf67be50417f59c2c2f167def9a775/'+k,
                    'https://www.modelscope.cn/models/'+MODEL+'/resolve/master/'+k):
            try:
                with requests.get(url,stream=True,timeout=(12,75))as r:
                    print(k,r.status_code,r.headers.get('content-length'),flush=True)
                    if r.status_code!=200:continue
                    with tmp.open('wb') as f:
                        for b in r.iter_content(1<<20):
                            f.write(b)
                if sha(tmp)==pins[k]:
                    tmp.rename(p)
                    print(k,'verified',flush=True)
                    return
            except Exception as e: print(k,type(e).__name__,flush=True)
        raise RuntimeError('No verified download: '+k)
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        list(ex.map(fetch,pins))

import sys, os, json, itertools
if '--fetch' in sys.argv:
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        download()
assert __debug__ and all(sha(CACHE/k)==v for k,v in pins.items())
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
import torch, transformers, tokenizers
from transformers import Qwen2ForCausalLM, DynamicCache
from tokenizers import Tokenizer
torch.set_num_threads(6)
torch.manual_seed(71)
torch.set_grad_enabled(False)
model=Qwen2ForCausalLM.from_pretrained(CACHE,local_files_only=True,dtype=torch.float32,
                                       attn_implementation='eager',use_safetensors=True).eval()
tok=Tokenizer.from_file(str(CACHE/'tokenizer.json'))
assert model.config.layer_types==['full_attention']*24
def ids(s): return tok.encode(s).ids
def block(s,n):return torch.tensor([ids(s)]*n)
def ln(c):return 0 if c is None else c[0][0].shape[2]
def run(x,cache=None,hide=(),score=False,native=False):
    b,t=x.shape
    p=ln(cache)
    m=torch.triu(torch.full((t,p+t),-torch.inf),diagonal=p+1)
    for u,v in hide:
        assert 0<=u<v<=p
        m[:,u:v]=-torch.inf
    assert torch.isfinite(m).any(-1).all()
    assert not native or not hide
    y=model.model(input_ids=x,past_key_values=None if cache is None else DynamicCache(cache),
        use_cache=True,attention_mask=None if native else {'full_attention':m[None,None]})
    pairs=[(l.keys,l.values)for l in y.past_key_values.layers]
    if score:
        out=model.lm_head(y.last_hidden_state[:,-1])
        assert torch.isfinite(out).all()
        return out
    assert ln(pairs)==p+t
    return pairs
def change(c,from_c,span,levels):
    out=[]
    i,j=span
    for d,entry in enumerate(c):
        pair=list(entry)
        if d in levels:
            for l in [0,1]:
                t=pair[l].clone()
                t[:,:,i:j]=from_c[d][l][:,:,i:j]
                pair[l]=t
        out.append(tuple(pair))
    return out
def byrow(c,index):
    return [tuple(y[index] for y in x) for x in c]
def diff(c,d,span):
    i,j=span
    return [max((a[:,:,i:j]-b[:,:,i:j]).abs().max().item() for a,b in zip(x,y)) for x,y in zip(c,d)]
def mags(c,d,span):return [j for j,r in enumerate(diff(c,d,span)) if r!=0]
def dmax(u,v):return (u-v).abs().max().item()
def uniform(c,span):
    x=byrow(c,[0]*len(c[0][0]))
    return max(diff(c,x,span))
# Questions always come after the two fixed text blocks. No answer appears in either block.
keys='ABCD'
digits='1234'
perms=[''.join(y) for y in itertools.permutations(digits)]
P='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHere are four codes:\n'
def evidence(y):return ''.join(f'{k}: {v}\n' for k,v in zip(keys,y))
first='End of the list.\n'
second='Please answer the following question.\n'
def ask(k):return f'What is the code for {k}? Answer with a single digit.<|im_end|>\n<|im_start|>assistant\n'
cid=torch.tensor([ids(t)[0] for t in digits])
assert all(len(ids(d))==1 for d in digits)
for y in perms:
    for k in keys:
        parts=(P,evidence(y),first,second,ask(k))
        assert ids(''.join(parts))==sum([ids(a) for a in parts],[])
N=len(perms)
x=torch.tensor([ids(P+evidence(y)) for y in perms])
a,b=block(first,N),block(second,N)
q=torch.tensor([ids(ask(k)) for k in keys])
E=(len(ids(P)),x.shape[1])
A=(E[1],E[1]+a.shape[1])
B=(A[1],A[1]+b.shape[1])
def say(s):print(s,file=sys.stderr,flush=True)
say('Loaded. Prefix shapes '+str([E,A,B,q.shape]))
base=run(x)
saved_a=run(a,base)
open_b=run(b,saved_a)
relay=run(b,saved_a,[E])
cut=run(b,saved_a,[E,A])
assert uniform(base,(0,E[0]))==0 and uniform(cut,B)==0
assert uniform(saved_a,A)>0
def structural():
    # Fixed recipient 1234, donor swaps its first two values. Change E at one physical layer only.
    pick=[0,perms.index('2134')]
    src=byrow(base,pick)
    null=byrow(src,[0,0])
    aa,bb=a[:2],b[:2]
    def z(c):return run(q[[0,0]],c,[E,A],True)
    def dz(c):
        w=z(c)
        return dmax(w[0],w[1])
    def layers(c,span):return mags(c,byrow(c,[0,0]),span)
    table={}
    for i in (20,21,22,23):
        ca=run(aa,change(null,src,E,[i]))
        cb=run(bb,ca,[E])
        c0=byrow(ca,[0,0])
        removed=run(bb,change(ca,c0,A,[22]),[E])
        wrong=run(bb,change(ca,c0,A,[23]),[E])
        assert max(diff(cb,wrong,B))==0 and dmax(z(cb),z(wrong))==0
        if i>=21:assert uniform(removed,B)==0 and dz(removed)==0
        if i>=22:assert uniform(cb,B)==0 and dz(cb)==0
        if i==21:assert layers(cb,B)==[23] and dz(cb)>0
        assert all(t>i for t in layers(ca,A)) and all(t>i+1 for t in layers(cb,B))
        table[i]=dict(changed_A=layers(ca,A),changed_B=layers(cb,B),max_A=uniform(ca,A),max_B=uniform(cb,B),
            final_logit=dz(cb),restore_A22_Bmax=uniform(removed,B),restore_A22_final=dz(removed),
            restore_A23_Bmax=uniform(wrong,B),restore_A23_final=dz(wrong))
    return table
st=structural()
say('Structural checks '+str(st))
# Equivalence with unmodified, one-shot forward on all four questions of the first table.
one=run(torch.cat([x[[0]*4],a[:4],b[:4],q],1),score=True,native=True)
staged=run(q,byrow(open_b,[0]*4),score=True)
gap=dmax(one,staged)
assert gap<0.002 and torch.equal(one.argmax(1),staged.argmax(1))
say('Native comparison '+str(gap))
# Retrospective decoding assay. All positions and layers, FP64 distances; no fitted hyperparameters.
# Use both directions of the even/odd disjoint 12-world split. Keys and digit set stay fixed.
def probe(c,span):
    i,j=span
    feat=torch.cat([v[:,:,i:j].reshape(N,-1) for pair in c for v in pair],1).double()
    y=torch.tensor([[digits.index(d)for d in p]for p in perms])
    fold=torch.tensor([sum(int(a>b) for t,a in enumerate(p) for b in p[t+1:])%2 for p in perms])
    distances=torch.pdist(feat,p=float('inf'))
    directions=[]
    for t in [0,1]:
        u=feat[fold==t]
        a=y[fold==t]
        v=feat[fold!=t]
        b=y[fold!=t]
        assert u.size(0)==v.size(0)==12
        cols=[]
        tied=0
        for k in range(4):
            assert torch.bincount(a[:,k]).tolist()==torch.bincount(b[:,k]).tolist()==[3]*4
            centers=torch.stack([u[a[:,k]==d].mean(0) for d in range(4)])
            ds=torch.cdist(v,centers,compute_mode='donot_use_mm_for_euclid_dist')
            tied+=int((ds.topk(2,largest=False).values.diff(dim=-1)==0).sum())
            cols.append(ds.argmin(-1))
        hit=(torch.stack(cols,1)==b)
        directions.append(dict(train_parity=t,correct=int(hit.sum()),whole=int(hit.all(1).sum()),
                               per_key=hit.sum(0).tolist(),ties=tied))
    return dict(shape=list(feat.shape),min_pair_max_abs=float(distances.min()),
        max_pair_max_abs=float(distances.max()),folds=directions,
        correct=sum(r['correct'] for r in directions),whole=sum(r['whole'] for r in directions))
lookup={k:probe(cache,span) for k,cache,span in [('source',base,E),('first',saved_a,A),
    ('second_open_write',open_b,B),('second_relay',relay,B),('no_path',cut,B)]}
say('diagnostic probe '+str(lookup))
assert lookup['no_path']['min_pair_max_abs']==lookup['no_path']['max_pair_max_abs']==0
def scores(c,hide,control=False):
    rows=[]
    for u in range(0,N,4):
        zz=run(q.repeat(4,1),byrow(c,[i for i in range(u,u+4) for _ in keys]),hide,True)
        if control:
            assert dmax(zz,zz[:4].repeat(4,1))==0
            if u==0: ref=zz[:4].clone()
            assert dmax(zz[:4],ref)==0
        for i in range(4):
            z=zz[4*i:4*i+4]
            v=z[:,cid]
            best=z.argmax(-1)
            y=torch.tensor([digits.index(l) for l in perms[u+i]])
            vis=(best[:,None]==cid[None]).any(1)
            rows.append(dict(truth=perms[u+i],raw_ids=best.tolist(),raw=[tok.decode([k]) for k in best.tolist()],
                free=(best==cid[y]).tolist(),in_four=vis.tolist(),forced_set=(v.argmax(-1)==y).tolist(),digit_scores=v.tolist()))
    def s(k):
        return [sum(sum(r[k]) for r in rows),sum(all(r[k]) for r in rows)]
    v=torch.tensor([row['digit_scores'] for row in rows],dtype=torch.float64)
    y=torch.tensor([[digits.index(v)for v in p] for p in perms])
    g=v.gather(-1,y[:,:,None]).squeeze(-1)
    return dict(first_token=s('free'),format=s('in_four'),choice=s('forced_set'),
                distinct_raw_tuples=len(set(tuple(r['raw_ids'])for r in rows)),
                correct_minus_others=((4*g-v.sum(-1))/3).mean().item(),records=rows)
runs={}
for name,c,hide in [('open',open_b,[]),('source_only',open_b,[A,B]),('first_only',open_b,[E,B]),
                    ('second_open_write',open_b,[E,A]),('second_relay',relay,[E,A]),('no_path',cut,[E,A]),('reopen_E',relay,[A])]:
    r=scores(c,hide,name=='no_path')
    say(name+' '+str({k:v for k,v in r.items() if k!='records'}))
    runs[name]=r
assert uniform(relay,B)>0
print(json.dumps(dict(model=MODEL,sha256=pins,python=sys.version.split()[0],torch=torch.__version__,
    transformers=transformers.__version__,tokenizers=tokenizers.__version__,threads=torch.get_num_threads(),
    code_sha256=sha(Path(__file__)),spans=[E,A,B],Q=q.shape[-1],native_gap=gap,structure=st,
    max_deltas=dict(prefix=uniform(base,(0,E[0])),A=uniform(saved_a,A),B=uniform(relay,B),cut_B=uniform(cut,B)),
    lookup=lookup,runs=runs),allow_nan=False,ensure_ascii=True))
