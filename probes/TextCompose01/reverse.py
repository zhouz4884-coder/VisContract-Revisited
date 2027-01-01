"""Ordinary decoding, target A. Full-vocabulary pooling and a row-alignment challenge."""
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
def ev(v,order):return ''.join(f'Box {i+1} has code {v[i]+5}.\n' for i in order)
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

from worlds import comp
from collections import Counter
ref=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))['ordinary']['F']
def act(x,t):
    pi,vi=x
    r=tuple((i+t)%4 for i in range(4))
    s=tuple((i-t)%4 for i in range(4))
    return perm.index(comp(r,perm[pi])),perm.index(comp(perm[vi],s))
orbits=[[act(x,t) for t in range(4)]for x in pairs if perm[x[0]][0]==0]
assert len(orbits)==144 and sorted(sum(orbits,[]))==pairs
def truth(x):
    p,v=map(perm.__getitem__,x)
    return v[p[0]],v[3-p[0]]
for g in orbits:
    assert len({truth(x)[0]for x in g})==1 and all(truth(x)[0]!=truth(x)[1]for x in g)
def assess(z,xx):
    out=Counter()
    for scores,x in zip(z,xx):
        true,other=truth(x)
        choices=scores[digits[1]]
        first=int(scores.argmax())
        chosen=int(choices.argmax())
        out.update(n=1,full=int(first==digits[1][true]),choice=int(chosen==true),
                   reverse_row_full=int(first==digits[1][other]),reverse_row_choice=int(chosen==other),
                   valid=int(first in digits[1]),tie_full=int(scores.topk(2).values.diff()==0),
                   tie_choice=int(choices.topk(2).values.diff()==0))
    return out
start=time.monotonic()
x=rows([intro+ep(p)for p in perm])
a=run(x,native=True)
data={'hash':sha(Path(__file__))}
for name,order in [('same',range(4)),('reverse',range(3,-1,-1))]:
    buf=Counter();pool=Counter();max_error=0;direct_gap=0
    for s in range(0,len(orbits),6):
        gs=orbits[s:s+6]
        ix=sum(gs,[])
        y=rows([ev(perm[j],order) for i,j in ix])
        assert list(y.shape)==[24,32]
        for i,j in ix:assert ids(intro+ep(perm[i])+ev(perm[j],order)+F)==ids(intro+ep(perm[i]))+ids(ev(perm[j],order))+ids(F)
        h=run(y,byrow(a,[i for i,j in ix]),native=True)
        z=run(block(F,24),h,score=True,native=True)
        if s==0:
            zz=run(torch.cat([x[[i for i,j in ix]],y,block(F,24)],dim=1),score=True,native=True)
            direct_gap=(zz-z).abs().max().item()
            assert direct_gap<.003 and torch.equal(zz.argmax(1),z.argmax(1))
        if name=='same':
            rr=[ref[i*24+j] for i,j in ix]
            max_error=max(max_error,(torch.tensor([r['values'] for r in rr])-z[:,digits[1]]).abs().max().item())
            assert max_error<.003 and z.argmax(1).tolist()==[r['token_id']for r in rr]
        buf.update(assess(z,ix))
        mean=z.double().reshape(6,4,-1).mean(1)
        pool.update(assess(mean.repeat_interleave(4,0),ix))
        if (s+6)%48==0:emit((name,s+6,round(time.monotonic()-start,1)))
    data[name]=dict(single=dict(buf),pooled=dict(pool),max_replay_error=max_error if name=='same'else None,whole_gap=direct_gap)
with target.open('x',encoding='utf8',newline='\n')as f:print(json.dumps(data,indent=2),file=f)
