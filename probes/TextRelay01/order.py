"""Post-hoc check for key versus row. Run python -B order.py after relay.py --fetch."""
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

import os, sys, itertools, json
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
import torch
from transformers import Qwen2ForCausalLM
from tokenizers import Tokenizer
torch.set_num_threads(6)
torch.set_grad_enabled(False)
assert __debug__
for k,val in pins.items():assert sha(CACHE/k)==val
model=Qwen2ForCausalLM.from_pretrained(CACHE,local_files_only=True,dtype=torch.float32,
                                       attn_implementation='eager',use_safetensors=True).eval()
tok=Tokenizer.from_file(str(CACHE/'tokenizer.json'))
orders=['ABCD','BADC','CDAB','DCBA']
def parity(w):return sum(a>b for t,a in enumerate(w) for b in w[t+1:])%2
assert all(parity(w)==0 for w in orders) and all(len(set(g))==4 for g in zip(*orders))
prefix='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHere are four codes:\n'
tail='End of the list.\nPlease answer the following question.\n'
worlds=list(itertools.permutations(range(4)))
def collect(order,cut=False,anchors=False):
    examples=worlds if not anchors else [(j,j,j,j) for j in range(4)]*6
    text=[prefix+''.join(f'{key}: {v+1}\n' for key,v in zip(order,w))+tail for w in examples]
    x=torch.tensor([tok.encode(t).ids for t in text])
    assert list(x.shape)==[24,50]
    assert all(torch.equal(x[:,i],x[0,i].expand(24)) for i in range(50) if i not in [22,27,32,37])
    mask=torch.triu(torch.full((50,50),-torch.inf),diagonal=1)
    mask[44:,19:(44 if cut else 39)]=-torch.inf
    out=model.model(input_ids=x,attention_mask={'full_attention':mask[None,None]},use_cache=True)
    return torch.cat([t[:,:,44:50].reshape(24,-1)for lay in out.past_key_values.layers
                      for t in [lay.keys,lay.values]],1).double()
def evalset(train,test):
    counts=[0,0,0,0]
    whole=[0,0]
    for fold in [0,1]:
        # Held-out world has both an unseen sequence of digits and an unseen key-value mapping.
        a=[u for u in train if u[1]==fold]
        b=[u for u in test if u[1]!=fold]
        for coord in [2,3]:
            ya=torch.tensor([u[coord]for u in a])
            yb=torch.tensor([u[coord]for u in b])
            feat=torch.stack([u[0]for u in a])
            z=torch.stack([u[0]for u in b])
            hits=[]
            for k in range(4):
                means=torch.stack([feat[ya[:,k]==d].mean(0) for d in range(4)])
                dist=torch.cdist(z,means,compute_mode='donot_use_mm_for_euclid_dist')
                hit=dist.argmin(1)==yb[:,k]
                counts[2*(coord-2)]+=int(hit.sum())
                counts[2*(coord-2)+1]+=len(hit)
                hits.append(hit)
            whole[coord-2]+=int(torch.stack(hits,1).all(1).sum())
    return dict(by_key=counts[:2],by_row=counts[2:],key_whole=whole[0],row_whole=whole[1])
data={}
zeroed={}
for order in orders:
    features=collect(order)
    # Post-hoc nuisance offset from extra constant tables. No evaluation table used to fit the offset.
    anchor=collect(order,anchors=True).mean(0)
    null=collect(order,True)
    assert torch.equal(null,null[:1].expand_as(null))
    data[order]=[]
    for u,w in zip(features,worlds):
        by_key=[w[order.index(letter)]for letter in orders[0]]
        assert parity(by_key)==parity(w)
        data[order].append((u,parity(w),by_key,list(w)))
    zeroed[order]=[(u-anchor,*rest) for u,*rest in data[order]]
    print('processed',order,file=sys.stderr,flush=True)
paired={i+'-'+j:evalset(data[i],data[j])for i in orders for j in orders}
hold={j:evalset(sum((data[i]for i in orders if i!=j),[]),data[j])for j in orders}
centered={i+'-'+j:evalset(zeroed[i],zeroed[j])for i in orders for j in orders}
centered_holdout={j:evalset(sum((zeroed[i]for i in orders if i!=j),[]),zeroed[j])for j in orders}
print(json.dumps(dict(sha256=sha(Path(__file__)),paired=paired,holdout=hold,cut_all_identical=True,
                      centered=centered,centered_holdout=centered_holdout)))
