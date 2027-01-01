"""Standalone FP64 equations for one causal path in the frozen 24-layer Qwen2 model.
Run after relay.py --fetch. All conditions use separate batch-size-one forwards.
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

import torch, json, sys
from safetensors.torch import load_file
from tokenizers import Tokenizer
assert __debug__
for k,val in pins.items():assert sha(CACHE/k)==val
torch.set_num_threads(6)
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
w=load_file(CACHE/'model.safetensors')
c=json.loads((CACHE/'config.json').read_bytes())
token=Tokenizer.from_file(str(CACHE/'tokenizer.json'))
ids=lambda s:token.encode(s).ids
def pieces(values,key):
    return ['<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHere are four codes:\n',
        ''.join(f'{k}: {v}\n'for k,v in zip('ABCD',values)),
        'End of the list.\n','Please answer the following question.\n',
        f'What is the code for {key}? Answer with a single digit.<|im_end|>\n<|im_start|>assistant\n']
def prompt(v,key='A'):return ids(''.join(pieces(v,key)))
arms=[(i,k) for i in [20,21,22,23] for k in [None,22,23]]

n,t=1,68
assert [len(ids(y)) for y in pieces('1234','A')]==[19,20,5,6,18]
E,A,B=slice(19,39),slice(39,44),slice(44,50)
mask=torch.triu(torch.full((n,1,t,t),-torch.inf),diagonal=1)
mask[:,:,B,E]=-torch.inf
mask[:,:,50:,19:44]=-torch.inf
d=c['hidden_size']//c['num_attention_heads']
omega=c['rope_theta']**(-torch.arange(0,d,2,dtype=torch.float64)/d)
ang=(torch.arange(t)[:,None]*omega[None,:]).repeat(1,2)
def rot(h):
    a,b=h.chunk(2,-1)
    return h*ang.cos()+torch.cat((-b,a),dim=-1)*ang.sin()
def rms(h,key):
    return h*torch.rsqrt(h.square().mean(-1,keepdim=True)+c['rms_norm_eps'])*w[key+'.weight']
def linear(h,key):
    y=h@w[key+'.weight'].T
    return y+w[key+'.bias'] if key+'.bias'in w else y

for name in w:w[name]=w[name].double()
def single(values='1234',key='A',i=None,restore=None,unmasked=False):
    # Batch-one causal recomputation. Only K,V at designated rows and layers may be replaced.
    x=torch.tensor([prompt(values,key)])
    assert list(x.shape)==[n,t]
    h=w['model.embed_tokens.weight'][x]
    m=torch.triu(torch.full_like(mask,-torch.inf),diagonal=1) if unmasked else mask
    states=[]
    for l in range(24):
        p=f'model.layers.{l}.'
        r=rms(h,p+'input_layernorm')
        def proj(name):return linear(r,p+'self_attn.'+name+'_proj').reshape(n,t,-1,d).transpose(1,2)
        q,k,v=rot(proj('q')),rot(proj('k')),proj('v')
        for j,y in enumerate((k,v)):
            if i==l:y[:,:,E]=donor[l][j][:,:,E]
            if restore==l:y[:,:,A]=recipient[l][j][:,:,A]
        states.append((k,v))
        f=c['num_attention_heads']//c['num_key_value_heads']
        weight=torch.softmax((q@k.repeat_interleave(f,1).transpose(-1,-2))/(d**0.5)+m,-1)
        h=h+linear((weight@v.repeat_interleave(f,1)).transpose(1,2).reshape(n,t,-1),p+'self_attn.o_proj')
        r=rms(h,p+'post_attention_layernorm')
        h=h+linear(torch.nn.functional.silu(linear(r,p+'mlp.gate_proj'))*linear(r,p+'mlp.up_proj'),p+'mlp.down_proj')
    z=linear(rms(h[:,-1],'model.norm'),'model.embed_tokens')[0]
    assert torch.isfinite(z).all()
    return states,z
recipient,z0=single()
donor,_=single('2134')
gap=lambda a,b:(a-b).abs().max().item()
repeated=gap(z0,single()[1])
assert repeated==0
results=[]
for i,restore in arms:
    states,z=single(i=i,restore=restore)
    def diff(part):return [max(gap(a[:,:,part],b[:,:,part])for a,b in zip(row,ref))for row,ref in zip(states,recipient)]
    def changed(part):return [l for l,g in enumerate(diff(part))if g!=0]
    r=dict(layer=i,restore=restore,changed_A=changed(A),changed_B=changed(B),max_B=max(diff(B)),
        max_logit=gap(z,z0),winner_changed=bool(z.argmax()!=z0.argmax()))
    print(i,restore,r,file=sys.stderr,flush=True)
    if i>=22 or (i==21 and restore==22):assert r['max_B']==r['max_logit']==0
    if restore==None:save=z
    if restore==23:assert gap(z,save)==0
    results.append(r)
assert results[3]['max_logit']>0 and results[3]['changed_B']==[23]
full=torch.stack([single(key=k,unmasked=True)[1] for k in 'ABCD'])
print(json.dumps(dict(sha256=sha(Path(__file__)),duplicate_gap=repeated,cases=results,
    unmasked_digit_logits=full[:,[ids(s)[0]for s in '1234']].tolist(),unmasked_argmax=full.argmax(1).tolist())))
