"""Post-gate CPU-only equation audit. Use locked actions. No new model forward."""
from lock14 import Z,digest,put
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch, json, sys
from pathlib import Path
from capture14 import old,raw_cal
from pack12 import scale
from view14 import inspect_archive
def read(f):return json.loads(f.read_bytes())
def load(f,h):
 assert digest(f)==h
 return torch.load(f,weights_only=True,map_location='cpu')
def main(tag):
 torch.set_num_threads(3)
 assert not torch.cuda.is_initialized()
 specpath=Z/'private'/('weights_'+tag)
 spec=read(specpath/'weights.json')
 rot=old.r.policy(old.tables[tag+'_rot'])
 layers=[]
 for i,owner in enumerate(spec['rule']['owner']):
  w=load(specpath/f'w{i:02d}.pt',spec['weights'][str(i)]['sha'])
  layers.append((owner,w.double(),read(Z/'public/evalA'/tag/f'sites{i:02d}.json')['rows']))
 cert=[]
 for j in range(12):
  meta=old.G.calmeta(tag,j)
  fp=old.G.fileok(old.G.calpath(tag,j)/f'c{j:02d}.pt',meta['tensor'])
  bf=load(fp,meta['tensor'])
  raw,sha=raw_cal(tag,j,'12')
  cols=inspect_archive(raw,spec['rule'],'12',sha)
  pub=read(Z/'public/capA'/tag/f'{j:02d}.json')
  xs=load(Z/'private/capA'/tag/f'{j:02d}.low.pt',pub['files']['low'])
  ref=load(Z/'private/capA'/tag/f'{j:02d}.score.pt',pub['files']['score'])
  pars=read(Z/'public/fitA'/tag/f'params_{j}.json')['params']
  s,n=cols.s,cols.N
  assert s==bf['s'] and n==bf['N'] and sha==pub['receipt']
  for i,(owner,W,records) in enumerate(layers):
   x=xs[i];q=x['q'].double()
   r=records[j];k0,v0=bf['full'][owner]
   _,buf,h,d,b=cols[owner][1]
   gain=rot[1,2] if owner in spec['rule']['sources']['global'] else 1.
   vt=scale(buf,owner,1,gain,h,d,b,s,n,'rot',torch.device('cpu'))[0,:,s:s+n]
   H=q.shape[0];group=torch.arange(H)//(H//h)
   start=slice(s,s+n)
   z=torch.einsum('gd,gnd->gn',q,k0[0,group,start].double())*x['scale']
   p=z.softmax(-1)
   vbf=torch.einsum('gn,gnd->gd',p,v0[0,group,start].double())
   a=(z.logsumexp(-1)-x['logt']).sigmoid()
   err=max((ref[i][jj]-t).abs().max().item()for jj,t in [('zstar',z),('astar',a),('vstar',vbf)])
   assert err<1e-9
   beta=torch.tensor(pars[i]['beta'],dtype=torch.double)
   p0=x['z'].softmax(-1);dprob=(x['z']*beta[:,None]).softmax(-1)-p0
   def agg(l):return torch.einsum('gn,gnd->gd',l,vt[group].double())
   def proj(l):return W@l.flatten()
   u=proj(x['alpha'][:,None]*agg(dprob))
   e=proj(x['alpha'][:,None]*agg(p-p0))
   ev=proj(x['alpha'][:,None]*(vbf-agg(p)))
   ea=proj((a-x['alpha'])[:,None]*(vbf-x['text']))
   ts,tf=r['t']['SS'],r['t']['SF']
   delta=tf-ts;den=r['scale']
   def gain(target):return float(delta*(u@(2*target-(ts+tf)*u))/den)
   c0=gain(e);cv=gain(e+ev);ca=gain(e+ev+ea)
   shift=float(2*delta*(u@ev)/den);mass=float(2*delta*(u@ea)/den)
   assert max(abs(cv-c0-shift),abs(ca-cv-mass))<1e-9
   gap=[b0-(r[k]['SS']-r[k]['SF'])for b0,k in zip([c0,cv,ca],['L','RV','RAV'])]
   cert.append(dict(j=j,layer=i,frozen_steps=[ts,tf],K=c0,V=cv,VA=ca,change_V=shift,change_mass=mass,
      err_reference=err,decode_sensitivity=gap))
  print('checked',tag,j)
  del bf,ref,xs
 assert not torch.cuda.is_initialized()
 put('public/retarget_'+tag+'.json',dict(verification='CPU only, fixed endpoints, CPU decoder rounding reported',model=tag,rows=cert))
if __name__=='__main__':main(sys.argv[1])
