"""Fixed low-carrier evaluation and second, independent FP64 verification."""
import json,sys,time,math
from calc14 import *
from lock14 import Z,digest,put
import verify14
import numpy as np
def readpars(d,device='cuda'):
 return {k:torch.tensor(d[k],device=device,dtype=torch.float64) for k in ('beta','theta','b','head','scale','Ebar','center','slope','alt')}
def array(x):return x.detach().cpu().double().numpy()
def secondary(x,W,src,par):
 v={k:array(src['V' if k=='F' else k]) for k in VS}
 codes={k:array(src['X'+k]) for k in ENS}
 return verify14.score(array(x.z),array(x.star),array(x.alpha),array(W),v,codes,{k:array(v) for k,v in par.items()})
def decompose(x,W,src,p,k):
 u=k.Fout;D=norm(u);C=2*x.a@u
 odd=torch.arange(len(k.fhead),device=u.device)%2
 U=headproj(k.fhead,W)
 parts={}
 for axis in ('post','pre'):
  if axis=='post':
   a=U[odd==0].sum(0);b=U[odd==1].sum(0);target=x.a
  else:
   a=(k.fhead*(odd==0)[:,None]).flatten()
   b=(k.fhead*(odd==1)[:,None]).flatten()
   target=x.rh.flatten()
  gamma=-2*a@b
  for k0,(f,s) in enumerate([(a,b),(b,a)]):
   c=2*(target@f);e=norm(f)
   b0,b1=p['alt'][k0+(0 if axis=='post' else 2)]
   h=safe(gamma,2*e)
   actual=clip(b0+h);static=clip(b1)
   t0=clip(safe(c,2*e));t1=clip(safe(c+gamma,2*e))
   parts[axis+str(k0)]=torch.stack([c,e,gamma,t0,t1,clip(b0),static,actual,(actual-static)*(c+gamma-e*(actual+static)),clip(b0)*(c-e*clip(b0)),static*(c+gamma-e*static)])
 return parts
def evaluate(x,W,src,g,par,independent=True):
 s=par['scale'];a=x.alpha;V=src['V'].double()
 calc=layer(x.z,a,W,src,par['beta'],g,par['theta'],par)
 u=calc.Fout;D=norm(u);C=2*x.a@u
 steps={key:t for key,t in calc.t.items() if key in CELLS or key.startswith('e')}
 steps['oracle']=clip(safe(C,2*D))
 calc.probs['oracle']=x.p+steps['oracle']*calc.d
 names=list(calc.probs)
 probs=torch.stack(list(calc.probs.values()))
 assert torch.isfinite(probs).all() and probs.min()>=-1e-14
 assert (probs.sum(-1)-1).abs().max()<=1e-9
 # Use only the actual decoded value for every final output.
 out=applyX(probs-x.p,V)*a[:,None]
 projected=project(out,W)
 LV=norm(projected-x.a)/s
 hv=(out-x.rh).square().sum((-1,-2))
 after=(x.base.double()+out).bfloat16()
 changed=(after!=x.base).any(-1).sum(-1)
 err_round=norm(project(after.double()-x.base.double(),W)-x.a)/s
 fp32=project(applyX((probs-x.p).float(),V.float())*a[:,None].float(),W.float()).double()
 err_fp=norm(fp32-x.a)/s
 p0v=applyX(x.p,V)
 Rv=project(a[:,None]*(x.vstar-p0v),W)
 Rboth=project(x.astar[:,None]*(x.vstar-x.text)-a[:,None]*(p0v-x.text),W)
 Lraw=LV*s
 Lbv=norm(projected-Rv)/s;Lba=norm(projected-Rboth)/s
 result={k:dict(zip(names,array(v).tolist())) for k,v in [('L',LV),('pre',hv),('Lraw',Lraw),('RV',Lbv),('RAV',Lba),('changed',changed),('L32',err_fp),('Lbf',err_round)]}
 base=[x.z.log_softmax(-1),(par['beta'][:,None]*x.z).log_softmax(-1)]
 labs=['raw','full']+['d'+k for k in DIR]+['freeze_d'+k for k in PARS]
 logs=torch.cat([torch.stack(base),calc.dlogs,torch.stack([(par['beta'][:,None]*x.z+par['theta'][3,0]*g[0]+par['theta'][3,1]*g[DIR.index(k)]).log_softmax(-1) for k in PARS])])
 assert (logs.exp()-torch.stack([calc.probs[k] for k in labs])).abs().max()<1e-10
 lf=x.star.log_softmax(-1)
 kl=((lf-logs)*x.pf).sum(-1);tv=(x.pf-logs.exp()).abs().sum(-1)*.5
 assert kl.min()>-1e-10
 for key,v in [('KLpos',kl),('TV',tv)]:
  result[key]=dict(zip(labs,array(v.mean(-1)).tolist()))
  result[key+'_mass']=dict(zip(labs,array(safe((v*a).sum(-1),a.sum())).tolist()))
 result['t']={k:float(v) for k,v in steps.items()}
 result['rawstep']={k:float(v) for k,v in calc.tr.items()}
 result['valid']={k:bool(v) for k,v in calc.valid.items()}
 result['C']=float(C);result['D']=float(D)
 result['E']=array(calc.E).tolist()
 result['scale']=float(s);result['alpha']=float(a.mean())
 result['D_head']=array(norm(calc.fhead)).tolist()
 result['C_head']=array(2*(calc.fhead*x.rh).sum(-1)).tolist()
 result['extra']=dict()
 for k in ('S','F'):
  r=projected[names.index('d'+k)]
  ts,tf=steps[k+'S'],steps[k+'F']
  proxy=norm(r-ts*u)-norm(r-tf*u)
  aligned=2*(tf-ts)*(u@(x.a-r))
  actual=norm(x.a-ts*u)-norm(x.a-tf*u)
  h=r-tf*u
  repair=2*(r-x.a)@h
  vsdirect=norm(x.a-r)-norm(x.a-tf*u)
  assert abs(proxy+aligned-actual)<=1e-9*(1+abs(actual))
  assert abs(repair-norm(h)-vsdirect)<=1e-9*(1+abs(vsdirect))
  if result['valid'][k+'F']:assert proxy>=-1e-9*(1+norm(r))
  result['extra'][k]=dict(proxy=float(proxy/s),alignment=float(aligned/s),actual=float(actual/s),move=float(D*(tf-ts)**2/s),discard=float(norm(h)/s),repair=float(repair/s),direct=float(vsdirect/s),bf_change=bool((after[names.index(k+'F')]!=after[names.index(k+'S')]).any()))
 result['background']={j:array(v).tolist() for j,v in decompose(x,W,src,par,calc).items()}
 # Independent attention and equal-visual-mass logit checks for all arms
 # (as the second definition, no use of a candidate-dependent new mass).
 newlog=probs.clamp_min(torch.finfo(torch.float64).tiny).log()+x.z.logsumexp(-1)[None,:,None]
 visu=(newlog.logsumexp(-1)-x.logt).sigmoid()
 y=visu[...,None]*(applyX(newlog.softmax(-1),V)-x.text)
 explicit=applyX(probs,V)*a[:,None]+(1-a[:,None])*x.text
 orig=x.text+a[:,None]*(p0v-x.text)
 ep1=(y+x.text-orig-out).abs().max()
 ep2=(explicit-orig-out).abs().max()
 assert max(ep1,ep2)<1e-9 and not result['changed']['raw']
 assert torch.equal((calc.p1-x.p),calc.d)
 result['verify']={'mass':float(ep1),'direct':float(ep2),'fp32_max':float((fp32-projected).abs().max()),'beta_identity':float((x.z.softmax(-1)-x.p).abs().max()),'max_probability_drift':float((probs.sum(-1)-1).abs().max())}
 if independent:
  q=secondary(x,W,src,par)
  err={}
  for field in ('L','KLpos','t'):
   err[field]=max(abs(result[field][k]-v) for k,v in q[field].items())
   for k,v in q[field].items():
    if abs(result[field][k]-v)>1e-9*(1+abs(v)):
     raise ArithmeticError((field,k,result[field][k],v))
  for key in ('C','D'):
   err[key]=abs(q[key]-result[key]);assert err[key]<=1e-9*(1+abs(q[key]))
  result['second']=q;result['error']=err
 return result
@torch.no_grad()
def run(tag,label,folder):
 from train14 import bank,Wof,one_layer,active_view,build_sources,load_json,validate_lock
 torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False
 start=time.monotonic()
 lock=validate_lock()
 b=bank(tag)
 paths=Z/'public'/label/tag
 params=[]
 for j in range(12):
  pp=load_json(paths/f'params_{j}.json')
  assert pp['implementation']==lock and pp['fold']==j
  params.append(pp['params'])
 root=Z/'public'/folder/tag
 owner=None
 for i,o in enumerate(b.rule['owner']):
  f=root/f'sites{i:02d}.json'
  if f.exists():
   assert load_json(f)['lock']==lock
   continue
  then=time.monotonic()
  if o!=owner:
   sources=None; sources=build_sources(b,o);owner=o
  W,xs=one_layer(b,i,sources,False)
  results=[]
  for j,x in enumerate(xs):
   t=time.monotonic()
   pars=params[j][i]
   assert sorted(pars['train'])==[k for k in range(12) if k!=j] and j not in pars['donors']
   src,g,who=active_view(b,x,j,j)
   v=evaluate(x,W,src,g,readpars(pars))
   v.update(j=j,donor=who,model=tag,layer=i,physical=o,N=x.z.shape[-1],seconds=time.monotonic()-t)
   results.append(v)
  put(f,dict(lock=lock,layer=i,sec=time.monotonic()-then,rows=results))
  del W,xs,results
  print(tag,'scored',i,'sec',round(time.monotonic()-then,2),'elapsed',round(time.monotonic()-start,1))
 print('VERIFIED',tag,'peak',torch.cuda.max_memory_allocated())
if __name__=='__main__':run(*sys.argv[1:])
