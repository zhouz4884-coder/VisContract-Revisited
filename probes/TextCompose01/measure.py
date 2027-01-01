"""Synthetic independent mappings. Python -B measure.py path_to_new_local_file.json
Use the TextRelay01 environment and its already verified public model cache.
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

import sys,os,json,time,subprocess
from worlds import perm,pairs,groups
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
assert __debug__ and len(list(groups()))==192
target=Path(sys.argv[1])
assert not target.exists()
assert all(sha(CACHE/k)==v for k,v in pins.items())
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

intro='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nEach person has one box. Each box has one code. Reply with just one digit.\n'
def ep(p):return ''.join(f'Box {i+1} belongs to {"ABCD"[p.index(i)]}.\n' for i in range(4))
def ev(v):return ''.join(f'Box {i+1} has code {x+5}.\n'for i,x in enumerate(v))
def ask(s):return s+'<|im_end|>\n<|im_start|>assistant\n'
P=ask('Which box belongs to A?')
V=[ask(f'What is the code of box {i+1}?') for i in range(4)]
F=ask('What is the code of the box belonging to A?')
def rows(s):return torch.tensor([ids(t)for t in s])
def byrow(cache,index):return [tuple(y[index]for y in x)for x in cache]
def cat(c,d):return [tuple(torch.cat((a,b),2) for a,b in zip(i,j))for i,j in zip(c,d)]
def tail(c,s):return [tuple(y[:,:,s:] for y in x) for x in c]
def gap(c,d):return max((a-b).abs().max().item() for i,j in zip(c,d) for a,b in zip(i,j))
digits=[[ids(l)[0]for l in s]for s in ['1234','5678']]
assert all(len(ids(l))==1 for l in '12345678')
def present(z,kind):
    sel=torch.tensor(digits[kind])
    top=z.argmax(1)
    sub=z[:,sel]
    win=sub.argmax(1)
    return [dict(idx=int(win[i]),valid=bool(top[i]==sel[win[i]]),tie=bool(z[i].topk(2).values.diff()==0),
                 values=sub[i].tolist(),choice_tie=bool(sub[i].topk(2).values.diff()==0))for i in range(len(z))]
def emit(s):print(s,flush=True)
u=len(ids(intro))
xs=rows([intro+ep(p) for p in perm])
ys=rows([ev(v)for v in perm])
a=xs.shape[1]
b=a+ys.shape[1]
for i,j in pairs:
    prefix=intro+ep(perm[i])+ev(perm[j])
    for q in [P,V[perm[i][0]],F]:
        assert ids(prefix+q)==xs[i].tolist()+ys[j].tolist()+ids(q)
base=run(xs)
assert gap([(k[:,:,:u],v[:,:,:u]) for k,v in base],[(k[:1,:,:u],v[:1,:,:u])for k,v in base])==0
second=tail(run(ys,base,[(u,a)]),a)
repeat=tail(run(ys,byrow(base,list(reversed(range(24)))),[(u,a)]),a)
assert gap(second,repeat)==0
def joint(idx):
    return cat(byrow(base,[i for i,j in idx]),byrow(second,[j for i,j in idx]))
def logits(ix,qq,mask=()):
    return run(rows(qq),joint(ix),mask,True)
# Positive and negative controls for row addressing and masking.
n=len(perm)
ix=[(j,j)for j in range(n)]
rev=[(j,n-1-j)for j in range(n)]
tasks={'P':P,'F':F,**{f'V{i}':v for i,v in enumerate(V)}}
isolated={}
for label,q in tasks.items():
    hide=[(a,b)]if label=='P' else [(u,a)]
    primary=logits(ix,[q]*n,hide)
    repeated=logits(rev if label=='P'else list(reversed(rev)),[q]*n,hide)
    assert torch.equal(primary,repeated)
    isolated[label]=present(primary,int(label!='P'))
onlyP=logits(ix,[F]*n,[(a,b)])
assert torch.equal(onlyP,logits(rev,[F]*n,[(a,b)]))
isolated['F_onlyP']=present(onlyP,1)
# Full single-pass causal block mask against pre-encoded cache, same absolute positions.
full=torch.cat((xs,ys,block(F,n)),1)
tt=full.shape[1]
m=torch.triu(torch.full((tt,tt),-torch.inf),1)
m[a:b,u:a]=-torch.inf
one=model.lm_head(model.model(input_ids=full,use_cache=False,attention_mask={'full_attention':m[None,None]}).last_hidden_state[:,-1])
staged=logits(ix,[F]*n)
delta=(one-staged).abs().max().item()
assert delta<.003 and torch.equal(one.argmax(-1),staged.argmax(-1))
emit(('masks checked',u,a,b,delta))
result=dict(meta=dict(model=MODEL,python=sys.version.split()[0],torch=torch.__version__,
        transformers=transformers.__version__,tokenizers=tokenizers.__version__,precision='float32',
        source={k:sha(Path(__file__).parent/k)for k in ('worlds.py','measure.py')},bounds=[u,a,b],control_gap=delta,
        v_cache_blocked_gap=gap(second,repeat),masked_query_controls='exact',target='A'),
        isolated=isolated,arms={})
# Each query starts from the exact same tensor values. Never append an answer to a later question.
for mode in ('F','P','V'):
    out=[]
    start=time.monotonic()
    for s in range(0,len(pairs),24):
        ix=pairs[s:s+24]
        qq=[F if mode=='F'else P if mode=='P'else V[perm[i][0]]for i,j in ix]
        out+=present(logits(ix,qq),int(mode!='P'))
        if len(out)%144==0:emit((mode,len(out),round(time.monotonic()-start,1)))
    result['arms'][mode]=out
with target.open('x',encoding='utf8')as f:json.dump(result,f,allow_nan=False)
emit('done')
