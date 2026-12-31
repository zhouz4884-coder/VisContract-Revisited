"""P0 low-state capture. Offline references are derived after the single-carrier run."""
from lock14 import Z,put,digest
import base13b as old
import sys,os,math,json,torch,time,hashlib
from types import SimpleNamespace
from pathlib import Path
r=old.r
kernel=r.mech.kernel
native=r.mech.base_apply
def ht(x):
 return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def safe_save(f,obj):
 f.parent.mkdir(exist_ok=True,parents=True)
 assert f.resolve()==f and f.is_relative_to(Z/'private')
 tmp=f.with_name(f.name+'.part.'+str(os.getpid()))
 torch.save(obj,tmp)
 os.link(tmp,f);tmp.unlink()
 return digest(f)
def context(m,s,N,delta,src,blocks,layout):
 p=SimpleNamespace(model=m,s=s,N=N,start=s+N,delta=delta,src=src)
 pl=r.catalog(m.tag,'rot')
 fold={'C':{str(i):[0.]*blocks[pl['owner'][i]][0].size(1) for i in m.rule['full']}}
 return kernel.make(p,[(blocks,pl['layouts'][layout],'0')],fold)
def scores(q,k):
 h,n,d=k.shape
 return (q.view(h,-1,d)@k.double().transpose(-1,-2)).reshape(-1,n)
def weighted(p,v):
 h,n,d=v.shape
 return (p.reshape(h,-1,n)@v.double()).reshape(-1,d)
def capture(m,s,N,delta,src,blocks,layout,prompt):
 h=context(m,s,N,delta,src,blocks,layout)
 states=[]
 def collect(cn,orig,mod,i,q,K,V,mask,kw,omit):
  assert i==len(states) and q.shape[0]==1 and q.dtype==torch.bfloat16 and not kw.get('softcap') and not kw.get('dropout',0)
  assert mask.shape[-1]==K.size(2) and K.shape==V.shape
  e=s+N
  if m.tag!='Q':assert K.size(2)<m.rule['window']
  scale=float(kw['scaling'])
  assert (scale==1. if m.tag=='B' else abs(scale-128**-.5)<1e-12),scale
  y,w=native(cn,orig,mod,i,q,K,V,mask,kw,omit)
  assert mask[...,s:e].abs().amax().item()==0
  q0=q[0,:,-1,:].contiguous().clone()
  qd=q0.double()*scale
  k0,v0=blocks[m.rule['owner'][i]]
  assert torch.equal(k0,K[:,:,:e]) and torch.equal(v0,V[:,:,:e])
  tx=scores(qd,torch.cat([K[0,:,:s],K[0,:,e:]],1))
  tx=tx+torch.cat([mask[0,:,-1,:s],mask[0,:,-1,e:]],-1).double()
  vt=torch.cat([V[0,:,:s],V[0,:,e:]],1)
  tv=weighted(tx.softmax(-1),vt)
  z=scores(qd,K[0,:,s:e])
  a=(z.logsumexp(-1)-tx.logsumexp(-1)).sigmoid()
  p=z.softmax(-1)
  v=V[0,:,s:e]
  vis=weighted(p,v)
  rec=tv+a[:,None]*(vis-tv)
  raw=y[0,-1].contiguous().clone()
  assert raw.shape==rec.shape and torch.equal(raw,(raw.double()+0).bfloat16())
  direct=weighted(torch.cat((z,tx),1).softmax(-1),torch.cat((v,vt),1))
  exact=(rec-direct).abs().max().item()
  assert exact<1e-9
  states.append(dict(q=q0,scale=scale,z=z,alpha=a,text=tv,logt=tx.logsumexp(-1),base=raw,exact=exact,native_gap=(rec-raw.double()).abs().max().item(),owner=m.rule['owner'][i]))
  return y,w
 kernel.apply=collect
 try:y=r.x.ready(h,prompt)[0,0].clone()
 finally:kernel.apply=native
 assert len(states)==len(m.rule['owner'])
 return y,states
def references(states,full,s,N):
 result=[]
 for row in states:
  k,v=full[row['owner']]
  z=scores(row['q'].double()*row['scale'],k[0,:,s:s+N])
  a=(z.logsumexp(-1)-row['logt']).sigmoid()
  result.append(dict(zstar=z,astar=a,vstar=weighted(z.softmax(-1),v[0,:,s:s+N])))
 return result
def raw_cal(tag,j,layout):
 assert tag in ('B','Q') and layout in ('12','21')
 item=old.G.legal(tag,j,True)
 cell=tag+'_rot'
 base=(old.G.D/old.G.rd(old.G.D/'calibration.lock.json')['cells'][cell]['file']).parent
 h=old.G.rd(old.G.fileok(base/f'i{j:02d}.json',old.tables[cell]['pages'][j]))
 assert item['src']==h['src']
 info=h['archive'][layout]
 return r.readfile(base/'store'/str(j)/(info['sha']+'.bin'),info),info['sha']
def boot(tag):
 m,meta=old.env(tag)
 hist=json.loads((Z/'design.lock.json').read_bytes())['history_env'][tag]
 assert all(meta[k]==v for k,v in hist.items()),hist
 assert len(m.rule['owner'])=={'B':35,'Q':28}[tag]
 env={k:meta[k] for k in ['tag','torch','transformers','cuda','prior_env','tf32','det','bench','native_hash','version']}
 env.update(card=int(os.environ['CUDA_VISIBLE_DEVICES']),layers=len(m.rule['owner']),device_name=torch.cuda.get_device_name(),sources=len(m.rule['price']))
 return m,env
@torch.no_grad()
def main(tag,out,lo,hi,layout='12'):
 path=Path('private')/out/tag
 pub=Path('public')/out/tag
 t=time.monotonic()
 m,meta=boot(tag)
 if not (Z/pub/'env.json').exists():put(pub/'env.json',meta)
 for j in range(int(lo),int(hi)):
  assert 0<=j<12
  name=f'{j:02d}'
  if (Z/pub/(name+'.json')).exists():continue
  t0=r.clock()
  torch.cuda.reset_peak_memory_stats()
  d=old.open_page(m,j,True)
  s,N=d.p.s,d.p.N
  prompt=d.histories[0]
  assert len(prompt)==len(d.expected[0])-d.expected[1]+1
  seq=(m,s,N,d.p.delta,d.p.src,d.packs[layout],layout,prompt)
  y,states=capture(*seq)
  ref=references(states,d.p.full,s,N)
  raw,ar=raw_cal(tag,j,layout)
  assert ar==d.receipt[layout][1]
  extra={}
  if j<2:
   base=ht(y)
   # Release every alternative before repeating the forward.
   del d
   again,trial=capture(*seq)
   assert ht(again)==base
   assert all(all(torch.equal(w[k],v[k]) for k in ('q','z','alpha','text','base')) for w,v in zip(states,trial))
   extra.update(donor_removed=True,identity=True)
  else:del d
  hashes={}
  for k,obj in [('low',states),('score',ref)]:
   hashes[k]=safe_save(Z/path/(name+'.'+k+'.pt'),obj)
  record=dict(j=j,model=tag,layout=layout,archive_bytes=len(raw),N=N,receipt=ar,input=old.G.key(prompt),output=ht(y),queries=[ht(x['q']) for x in states],scale=states[0]['scale'],heads=states[0]['q'].size(0),Nlayers=len(states),equal_bytes_12_21=True,payload_equality=True,checks=extra,files=hashes,exact=max(x['exact'] for x in states),native_gap=max(x['native_gap']for x in states),seconds=r.clock()-t0,peak=torch.cuda.max_memory_allocated(),version=digest(Path(__file__)),lock=digest(Z/'design.lock.json'))
  put(pub/(name+'.json'),record)
  print(tag,j,N,'s',round(record['seconds'],2),'MiB',record['peak']>>20,'elapsed',round(time.monotonic()-t,1))
  del seq,states,ref
if __name__=='__main__':main(*sys.argv[1:])
