"""Recover exact native projections using a verified frozen model, only in private area."""
import capture14 as core
from lock14 import put,Z,digest
import torch,sys,json
native=core.boot
def with_projection(tag):
 m,env=native(tag)
 path=Z/'private'/('weights_'+tag)
 finger={}
 for i,block in enumerate(m.lm.layers):
  w=block.self_attn.o_proj.weight.detach().cpu().contiguous().clone()
  f=path/f'w{i:02d}.pt'
  if f.exists():assert torch.equal(torch.load(f,weights_only=True,map_location='cpu'),w)
  else:core.safe_save(f,w)
  finger[i]=dict(sha=digest(f),shape=list(w.shape),dt=str(w.dtype))
 if not (path/'weights.json').exists():put(path/'weights.json',dict(rule=m.rule,weights=finger))
 return m,env
if __name__=='__main__':
 core.boot=with_projection
 core.main(*sys.argv[1:])
