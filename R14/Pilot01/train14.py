"""Fold-restricted feature bank and fits. Every retained row is an original first-answer site."""
from lock14 import put,Z,digest
import json,os,sys,time
import torch, numpy as np
import view14,perms14,fit14
from calc14 import *
from capture14 import raw_cal,safe_save,old
from pathlib import Path
from torch.nn.functional import pad
def load_json(f):return json.loads(f.read_bytes())
def state(f,h):
 assert digest(f)==h and f.resolve()==f
 return torch.load(f,weights_only=True,map_location='cpu')
def bank(tag,layout='12',cap='capA'):
 assert tag in 'BQ'
 path=Z/'private'/('weights_'+tag)
 spec=load_json(path/'weights.json')
 rule=spec['rule']
 assert rule['owner']==old.r.catalog(tag,'rot')['owner']
 fit=old.r.policy(old.tables[tag+'_rot'])
 pages=[]
 for j in range(12):
  raw,sha=raw_cal(tag,j,layout)
  cols=view14.inspect_archive(raw,rule,layout,sha)
  nm=f'{j:02d}'
  meta=load_json(Z/'public'/cap/tag/(nm+'.json'))
  assert meta['receipt']==sha and meta['N']==cols.N and meta['model']==tag and meta['lock']==digest(Z/'design.lock.json')
  assert meta['version']==digest(Z/'capture14.py')
  target=Z/'private'/cap/tag
  data={k:state(target/(nm+'.'+k+'.pt'),h) for k,h in meta['files'].items()}
  if j<2:
   cross=load_json(Z/'public'/'crossA'/tag/(nm+'.json'))
   if layout=='12':
    assert all(meta[k]==cross[k] for k in ('input','output','queries','N','model','layout'))
    assert cross['checks']['donor_removed'] and meta['checks']['donor_removed']
  pages.append(dict(j=j,N=cols.N,raw=raw,sha=sha,cols=cols,**data))
 assert len({row['sha'] for row in pages})==12
 return NS(tag=tag,layout=layout,rule=rule,fit=fit,pages=pages,path=path,spec=spec,n=len(rule['owner']))
def todev(d):
 return {k:(v.cuda() if torch.is_tensor(v) else v) for k,v in d.items()}
def build_sources(b,o):
 # CPU-prepared permutations, bound to archive hash and the unmodified view code.
 view14._permute=perms14.saved
 sources=[]
 for row in b.pages:
  src=view14.source(row['raw'],o,b.rule,torch.device('cuda'),b.layout,b.fit,row['sha'],columns=row['cols'],tag=b.tag)
  sources.append(src)
 return sources
def Wof(b,i):
 w=b.spec['weights'][str(i)]
 return state(b.path/f'w{i:02d}.pt',w['sha']).cuda().double()
def scores0(row,src,ref,W):
 z=row['z']; alpha=row['alpha']; x=ref['zstar']
 check=applyX((row['q'].double()*row['scale']),src['K'].double().transpose(-1,-2))
 assert (check-z).abs().max()<1e-9
 p=z.softmax(-1);pf=x.softmax(-1)
 V=src['V'].double()
 rh=applyX(pf-p,V)*alpha[:,None]
 R=project(rh,W)
 denom=norm(project((applyX(pf,V)-row['text'])*alpha[:,None],W))
 return NS(z=z,alpha=alpha,star=x,p=p,pf=pf,rh=rh,a=R,denom=denom,base=row['base'],text=row['text'],logt=row['logt'],vstar=ref['vstar'],astar=ref['astar'])
def pair_for(b,j,omit):
 train=[r for r in b.pages if r['j']!=omit]
 who=view14.choose_donor(b.pages[j]['sha'],b.pages[j]['N'],train)['j']
 assert who!=omit and who!=j
 return who
def one_layer(b,i,sources,trainmode=True):
 W=Wof(b,i);o=b.rule['owner'][i]
 items=[]
 for j,row in enumerate(b.pages):
  low=todev(row['low'][i]);assert low['owner']==o
  rr=scores0(low,sources[j],todev(row['score'][i]),W)
  rr.src=sources[j]
  rr.g=[yfeat(rr.z,rr.src,k) for k in DIR[:-1]]
  rr.mix={}
  for other in sorted({pair_for(b,j,t) for t in (range(12) if trainmode else [j])}):
   aux=view14.mismatch(rr.src,sources[other]['meta'])
   rr.mix[other]=(aux,yfeat(rr.z,aux,'M'))
  items.append(rr)
 return W,items
def active_view(b,x,j,omit):
 who=pair_for(b,j,omit)
 src,g=x.mix[who]
 return dict(x.src,**src),torch.stack(x.g+[g]),who
def contribution(x,W,beta,src):
 p1=(beta[:,None]*x.z).softmax(-1)
 d=p1-x.p
 U=headproj(applyX(d,src['V'].double())*x.alpha[:,None],W)
 u=U.sum(0)
 vals=[(norm(d)*x.alpha.square()).sum()]
 for name in VS:
  if name=='F':vals.append(norm(u))
  else:vals.append(norm(project(applyX(d,src[name].double())*x.alpha[:,None],W)))
 return U,torch.stack(vals)
def train_layer(b,W,xs,omit):
 ids=[j for j in range(12) if j!=omit]
 views=[active_view(b,xs[j],j,omit) for j in ids]
 n=max(xs[j].z.size(-1) for j in ids)
 def stack(vs,value=0.):
  return torch.stack([pad(v,(0,n-v.size(-1)),value=value) for v in vs])
 z=stack([xs[j].z for j in ids],-torch.inf)
 pf=stack([xs[j].pf for j in ids])
 beta=fit14.beta(z,pf)
 features=stack([v[1] for v in views]).transpose(0,1).contiguous()
 other=features.clone();other[0]=0.
 theta,ad=fit14.addr(z,pf,beta,features[0],other)
 assert theta[0,1]==0. and ad['projected_grad_inf']<=1e-7
 Us=[];As=[];Es=[]
 for j,(src,_,_) in zip(ids,views):
  u,e=contribution(xs[j],W,beta,src)
  Us.append(u);As.append(xs[j].a);Es.append(e)
 U=torch.stack(Us);A=torch.stack(As);E=torch.stack(Es)
 u=U.sum(1)
 C=2*(A*u).sum(-1);D=norm(u)
 s=torch.stack([xs[j].denom for j in ids]).mean().clamp_min(1e-12)
 b0=clip(safe(C.sum(),2*D.sum()))
 h,hd=fit14.head((U@U.transpose(-2,-1)).mean(0)/s,(U@A[:,:,None]).squeeze(-1).mean(0)/s,b0)
 assert hd['projected_grad_inf']<=1e-7
 # Two additive backgrounds. Raw b0 and b1 are re-fitted independently.
 alt=[]
 for Y,R in [(U,A),(torch.stack([applyX((beta[:,None]*xs[j].z).softmax(-1)-xs[j].p,src['V'].double())*xs[j].alpha[:,None] for j,(src,_,_) in zip(ids,views)]),torch.stack([xs[j].rh for j in ids]))]:
  for k in (0,1):
   if Y is U:
    first=Y[:,k::2,:].sum(1);second=Y[:,1-k::2,:].sum(1);ea=norm(first);a0=((R*first).sum(-1));gamma=-(first*second).sum(-1)
   else:
    first=Y[:,k::2,:];ea=first.square().sum((1,2));a0=(R[:,k::2,:]*first).sum((1,2));gamma=0.
   alt.append(torch.stack([safe(a0.sum(),ea.sum()),safe((a0+gamma).sum(),ea.sum())]))
 return dict(beta=beta,theta=theta,b=b0,head=h,scale=s,C=C,D=D,E=E,alt=torch.stack(alt),head_diag=hd,addr_diag=ad,donors=[r[2] for r in views],train=ids)
def finalize(params):
 e=fit14.energy(*[torch.stack([k[t] for k in params]) for t in ('C','D','E','scale')])
 for i,p in enumerate(params):
  assert torch.allclose(p['b'],e['b'][i],atol=1e-10,rtol=0)
  p.update(Ebar=e['bar'][i],center=e['center'][i],slope=e['slope'])
 return params
def tolist(v):
 return {k:(a.cpu().tolist() if torch.is_tensor(a) else a) for k,a in v.items()}
def validate_lock():
 lock=load_json(Z/'implementation.lock.json')
 for fn,h in lock['implementation'].items():
  assert digest(Z/fn)==h,fn
 return digest(Z/'implementation.lock.json')
def train(tag,label,layout='12',cap='capA',full=False):
 torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False
 start=time.monotonic();lk=validate_lock()
 b=bank(tag,layout,cap)
 out=Z/'private'/label/tag
 reports=Z/'public'/label/tag
 folds=[-1] if full else list(range(12))
 params={t:[] for t in folds}
 owner=None;cache=None
 for i,o in enumerate(b.rule['owner']):
  target=out/f'layer{i:02d}.pt'
  receipt=reports/f'layer{i:02d}.json'
  if receipt.exists():
   rec=load_json(receipt);assert rec['implementation']==lk and rec['layout']==layout
   p=state(target,rec['sha'])
  else:
   then=time.monotonic()
   if o!=owner:
    cache=None;cache=build_sources(b,o);owner=o
   W,xs=one_layer(b,i,cache)
   p={t:{k:(a.cpu() if torch.is_tensor(a) else a)for k,a in train_layer(b,W,xs,t).items()}for t in folds}
   fp=safe_save(target,p)
   audit=[dict(physical=x.src['audit'],mismatch=[a[0]['auditM'] for a in x.mix.values()]) for x in xs]
   put(receipt,dict(implementation=lk,layer=i,owner=o,layout=layout,model=tag,sha=fp,view=audit,sec=time.monotonic()-then,peak=torch.cuda.max_memory_allocated()))
   del W,xs
   print(tag,'fit layer',i,'seconds',round(time.monotonic()-then,2),'elapsed',round(time.monotonic()-start,1))
  for t in folds:params[t].append(p[t])
 for t in folds:
  f=reports/f'params_{t}.json'
  if f.exists():
   assert load_json(f)['implementation']==lk
   continue
  pp=finalize(params[t])
  put(f,dict(implementation=lk,fold=t,model=tag,layout=layout,params=[tolist(q) for q in pp]))
 print('TRAIN_OK',tag,'peak',torch.cuda.max_memory_allocated(),'seconds',round(time.monotonic()-start,2))
if __name__=='__main__':
 with torch.no_grad():train(*sys.argv[1:])
