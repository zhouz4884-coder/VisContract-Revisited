"""TextMatch01 model setup. Same public model data as TextRelay01. All forward passes CPU FP32."""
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
from itertools import permutations,product,combinations
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
assert __debug__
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

def ask(s):return s+'<|im_end|>\n<|im_start|>assistant\n'
P=ask('Which box belongs to A?')
V=[ask(f'What is the code of box {i+1}?') for i in range(4)]
F=ask('What is the code of the box belonging to A?')

import numpy as np
from transformers.models.qwen2 import modeling_qwen2 as q2
questions=[ask('What is the code of the box belonging to '+letter+'?')for letter in 'ABCD']
digits=torch.tensor([ids(str(j))[0]for j in range(5,9)])
def rows(strings):return torch.tensor([ids(s)for s in strings])
question=rows(questions)
def fan(c,n=4):return [tuple(x.repeat_interleave(n,0) for x in pair) for pair in c]
def table(names,values,L,R):
    return (''.join(f'Box {box} belongs to {name}.\n'for box,name in zip(L,names)),
        ''.join(f'Box {box} has code {v+5}.\n'for box,v in zip(R,values)))
def output(z):
    choice=z[:,digits]
    first=z.argmax(-1)
    valid=(first.unsqueeze(-1)==digits).any(-1)
    return choice.double().numpy().reshape(-1,4,4),valid.numpy().reshape(-1,4)
def put(filename,r):
    with Path(filename).open('x',encoding='utf8',newline='\n')as f:
        json.dump(r,f,allow_nan=False,indent=2,default=lambda x:x.tolist())
def byrow(c,index):return [tuple(y[index]for y in x) for x in c]
def cat(c,d):return [tuple(torch.cat((a,b),2) for a,b in zip(i,j))for i,j in zip(c,d)]
def tail(c,s):return [tuple(y[:,:,s:] for y in x) for x in c]
def gap(c,d):return max((a-b).abs().max().item() for i,j in zip(c,d) for a,b in zip(i,j))
