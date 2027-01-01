"""Post hoc sensitivity tests. python -B checks.py raw_primary.json raw_checks.json
Keep target A as the initial diagnostic, then ask B/C/D and restore the ordinary causal mask.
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

import sys,os, json, time
from worlds import pairs,perm
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
primary=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))

assert __debug__ and len(pairs)==576
target=Path(sys.argv[2])
assert not target.exists()
assert all(sha(CACHE/k)==v for k,v in pins.items())
os.environ['HF_HUB_OFFLINE']='1'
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

fquestions=[ask(f'What is the code of the box belonging to {key}?') for key in 'ABCD']
qs={'P':P,'P_wording':ask('What is the box number for A?'),'P_prefix':P+'Box '}
ask_modes=['P','P_wording','P_prefix','F','F_B','F_C','F_D']
for i in range(4):qs[ask_modes[i+3]]=fquestions[i]
for q in qs.values():
    for v in perm:assert ids(ev(v)+q)==ids(ev(v))+ids(q)
def read(z,kind):
    recs=present(z,kind)
    for pred,rr in zip(z.argmax(1).tolist(),recs):rr.update(token_id=pred,token=tok.decode([pred]))
    return recs
res={'hash':sha(Path(__file__)),'masked':{},'ordinary':{}}
start=time.monotonic()
for mode in ask_modes:
    k=int(mode.startswith('F'))
    result=[]
    for s in range(0,576,24):
        ix=pairs[s:s+24]
        zz=logits(ix,[qs[mode]]*24)
        if mode in ('P','F'):assert present(zz,k)==primary['arms'][mode][s:s+24]
        result.extend(read(zz,k))
    res['masked'][mode]=result
    emit(('paired',mode,round(time.monotonic()-start,1)))
# Independent ordinary causal control, exact same text, no block masks on either evidence.
for mode in ask_modes[3:]:res['ordinary'][mode]=[]
max_gap=0
for s in range(0,576,24):
    ix=pairs[s:s+24]
    h=run(ys,byrow(base,[i for i,j in ix]),native=True)
    for mode in ask_modes[3:]:
        q=block(qs[mode],24)
        zz=run(q,h,score=True,native=True)
        if s==0 and mode=='F':
            whole=run(torch.cat([xs[[0]*24],ys,q],1),score=True,native=True)
            max_gap=(whole-zz).abs().max().item()
            assert max_gap<.003 and torch.equal(whole.argmax(1),zz.argmax(1))
        res['ordinary'][mode].extend(read(zz,1))
    if (s+24)%144==0:emit(('ordinary',s+24,round(time.monotonic()-start,1)))
res['ordinary_control_gap']=max_gap
with target.open('x',encoding='utf8')as f:json.dump(res,f,allow_nan=False)
emit('done')
