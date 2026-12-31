"""R15 audit primitives. Only address explicitly whitelisted rows."""
import os,sys,json,hashlib,math,time
from pathlib import Path
from types import SimpleNamespace as NS
import torch
import base13b as old
G=old.G
r=old.r
Z=Path(__file__).resolve().parent
root=Z.parents[1]
H=lambda x:hashlib.sha256(x).hexdigest()
def sha(f):return H(Path(f).read_bytes())
def rd(f):return json.loads(Path(f).read_bytes())
def put(f,obj):
 f=Z/f
 assert f.resolve()==f and f.is_relative_to(Z)
 f.parent.mkdir(parents=True,exist_ok=True)
 t=f.with_name(f.name+'.'+str(os.getpid())+'.part')
 with t.open('x',encoding='utf8')as q:json.dump(obj,q,ensure_ascii=False,allow_nan=False,default=lambda v:v.item(),separators=(',',':'))
 os.link(t,f);t.unlink()
def ht(x):return H(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
def guard():
 assert G.W_HASH==sha(root/'R10/allow10.json')=='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
 assert len(G.W['cal'])==12 and len(G.W['dev'])==48
 assert len({k['parent'] for k in G.W['cal']+G.W['dev']})==60
 for k in ['B','E','Q']:
  for j in range(12):G.calmeta(k,j)
  for j in range(48):G.devmeta(k,j)
 for j,mode in [(-1,True),(12,True),(48,False)]:
  try:G.legal('E',j,mode)
  except PermissionError:continue
  raise ValueError('row boundary')
def model(tag):
 assert tag in ('E','B','Q')
 m,d=old.env(tag)
 meta={k:d[k] for k in ['prior_env','tag','transformers','torch','cuda','tf32','version','native_hash']}
 meta.update(card=int(os.environ['CUDA_VISIBLE_DEVICES']),model=torch.cuda.get_device_name(),layers=len(m.rule['owner']),readers=m.rule['full'],owner=m.rule['owner'])
 return m,meta
def save_rms(m):
 t={}
 for i,b in enumerate(m.lm.layers):
  n=b.post_attention_layernorm
  assert n.with_scale
  t[i]=dict(weight=n.weight.detach().clone().cpu(),eps=n.eps)
 f=Z/'private'/('xi_rms_'+m.tag+'.pt')
 if not f.exists():
  with f.open('xb') as o:torch.save(t,o)
 else:
  saved=torch.load(f,weights_only=True)
  assert all(torch.equal(saved[i]['weight'],w['weight']) and saved[i]['eps']==w['eps'] for i,w in t.items())
 return sha(f)
if __name__=='__main__':
 import inspect
 guard()
 tag=sys.argv[1];m,env=model(tag)
 if tag in 'BE':
  env['rms_sha']=save_rms(m)
  env['shared']=[i for i,b in enumerate(m.lm.layers)if b.self_attn.is_kv_shared_layer]
  env['rms_impl']=H(inspect.getsource(type(m.lm.layers[0].post_attention_layernorm)).encode())
  print('shared',env['shared'],env['readers'])
 env['mask']=G.W_HASH
 put('public/env_'+tag+'.json',env)
