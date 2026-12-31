"""Low-only mathematics for all visual positions. No data, label or model loader."""
import torch,math
from types import SimpleNamespace as NS
DIR=['K','KN','S','F','P1','P2','P3','M']
VS=['S','F','P1','P2','P3','M']
ENS=['K']+VS
STATIC=['raw','half','full','layer','head']
CELLS=['SS','SF','FS','FF','SP1','SP2','SP3','SM','FP1','FP2','FP3','FM','P1F','P2F','P3F','MF']
PARS=['S','P1','P2','P3','M']
def norm(x):return x.square().sum(-1)
def clip(x):return x.clamp(0.,1.)
def safe(num,den):
 return torch.where(den>0,num/torch.where(den>0,den,1.),0.)
def applyX(p,V):
 # [arms,queries,heads,N] (or [heads,N]); GQA uses contiguous subheads.
 kv,n,d=V.shape; shape=p.shape
 assert p.shape[-2]%kv==0 and p.shape[-1]==n
 x=p.reshape(-1,kv,shape[-2]//kv,n).transpose(0,1).reshape(kv,-1,n)
 return (x@V).reshape(kv,-1,shape[-2]//kv,d).transpose(0,1).reshape(*shape[:-1],d)
def project(a,W):
 return a.flatten(-2)@W.T
def headproj(a,W):
 return torch.einsum('hd,ohd->ho',a,W.view(W.shape[0],*a.shape))
def orth(k,x):
 y=k-k.mean(-1,keepdim=True)
 x2=norm(x);y2=norm(y)
 res=y-safe((x*y).sum(-1),x2)[...,None]*x
 r2=norm(res)
 ok=(x2>1e-24)&(r2>1e-20*torch.maximum(x2,y2))
 return torch.where(ok[...,None],res*safe(x2,r2).sqrt()[...,None],0.)
def feat(z,X):
 if z.shape[-1]<=2:return torch.zeros_like(z)
 x=z-z.mean(-1,keepdim=True)
 if X is None:
  k=torch.zeros_like(x)
  k[...,1:]+=x[...,:-1];k[...,:-1]+=x[...,1:]
  k[...,1:-1]/=2
 else:
  h,n,d=X.shape
  f=applyX(x,X)
  k=applyX(f,X.transpose(-1,-2))-x*norm(X).repeat_interleave(x.shape[-2]//h,0)
 return orth(k,x)
def yfeat(z,src,k):return feat(z,None if k=='KN' else src['X'+k])
def dists(z,beta,theta,g):
 p=z.softmax(-1);logits=beta[:,None]*z
 p1=logits.softmax(-1)
 # g [8,H,N] order K KN S F P1 P2 P3 M, dK uses a zero second column.
 pr=(logits[None]+theta[:,0,None,None]*g[0]+theta[:,1,None,None]*g).log_softmax(-1)
 return p,p1,pr
def layer(z,alpha,W,src,beta,g,theta,static,diag=True):
 # Actual inference. No oracle, BF tensors, training references or page identities.
 p,p1,logs=dists(z,beta,theta,g)
 d=p1-p
 t={};tr={};valid={};ev=[];projected={};rho={}
 d_hat={k:logs[i].exp()-p for i,k in enumerate(DIR)}
 b=static['b']
 for v in VS:
  F=src['V' if v=='F' else v].double()
  rho[v]=applyX(d,F)*alpha[:,None]
  us=project(rho[v],W)
  projected[v]=us
  den=norm(us);ev.append(den)
  names=[k for k in CELLS if (k[2:] if k[0]=='P' else k[1:])==v]
  hh=applyX(torch.stack([d_hat[k[:-len(v)]] for k in names]),F)*alpha[:,None]
  raw=safe(project(hh,W)@us,den)
  for idx,k in enumerate(names):
   valid[k]=den>1e-12*static['scale']
   tr[k]=raw[idx];t[k]=torch.where(valid[k],clip(raw[idx]),b)
 e=torch.stack([(norm(d)*alpha.square()).sum(),*ev])
 par=static
 phi=torch.log1p(safe(e,par['Ebar']))-par['center']
 energy=par['b']+phi*par['slope']
 for i,v in enumerate(ENS):t['e'+v]=clip(energy[i]);tr['e'+v]=energy[i]
 t.update(raw=b*0.,half=b*0.+.5,full=b*0.+1.,layer=b,head=par['head'][:,None])
 probs={k:p+t0*d for k,t0 in t.items()}
 for i,k in enumerate(DIR):probs['d'+k]=logs[i].exp()
 # Frozen-F-parameter swaps. Only the named entry view is changed.
 for v in PARS:
  i=DIR.index(v);coef=theta[3]
  pr=(beta[:,None]*z+coef[0]*g[0]+coef[1]*g[i]).softmax(-1)
  probs['freeze_d'+v]=pr
  num=(project(applyX(pr-p,src['V'].double())*alpha[:,None],W)*projected['F']).sum()
  tt=torch.where(valid['FF'],clip(safe(num,ev[1])),b)
  probs['freeze_'+v+'F']=p+tt*d
  pos=ENS.index(v);f=ENS.index('F')
  value=safe(e[pos],par['Ebar'][f]).log1p()-par['center'][f]
  probs['freeze_e'+v]=p+clip(b+par['slope'][f]*value)*d
 return NS(p=p,p1=p1,d=d,probs=probs,t=t,tr=tr,valid=valid,E=e,Fout=projected['F'],fhead=rho['F'],dlogs=logs)
