"""Post-hoc disaggregation of symbolic renaming and joint row rotation. Run after measure.py."""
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
target=Path(sys.argv[2])
assert not target.exists()
assert all(sha(CACHE/k)==v for k,v in pins.items())
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
import torch, transformers, tokenizers
from transformers import Qwen2ForCausalLM, DynamicCache
from tokenizers import Tokenizer
torch.set_num_threads(4)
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
def ep(p,h):return ''.join(f'Box {(i+h)%4+1} belongs to {"ABCD"[p.index(i)]}.\n' for i in range(4))
def ev(v,h):return ''.join(f'Box {(i+h)%4+1} has code {x+5}.\n'for i,x in enumerate(v))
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

first=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
out=dict(arms={},digest=sha(Path(__file__)),threads=4)
u=len(ids(intro))
t0=time.monotonic()
for h in range(4):
    xs=rows([intro+ep(p,h)for p in perm])
    ys=rows([ev(v,h)for v in perm])
    a=xs.shape[1]
    assert [a,a+ys.shape[1]]==[60,92]
    for i,j in pairs:
        assert ids(intro+ep(perm[i],h)+ev(perm[j],h)+F)==xs[i].tolist()+ys[j].tolist()+ids(F)
    base=run(xs)
    second=tail(run(ys,base,[(u,a)]),a)
    repeat=tail(run(ys,byrow(base,list(reversed(range(24)))),[(u,a)]),a)
    assert gap(second,repeat)==0
    result=[]
    for i in range(24):
        cache=cat(byrow(base,[i]*24),second)
        z=run(block(F,24),cache,score=True)
        result.extend(present(z,1))
    if h==0:
        old=first['arms']['F']
        assert all((r['idx'],r['valid'])==(s['idx'],s['valid'])for r,s in zip(result,old))
        out['recheck_max']=max(abs(x-y) for r,s in zip(result,old)for x,y in zip(r['values'],s['values']))
        assert out['recheck_max']<0.002
    out['arms'][h]=result
    emit(('symbol offset',h,round(time.monotonic()-t0,2)))
with target.open('x',encoding='utf8')as stream:json.dump(out,stream,allow_nan=False)
