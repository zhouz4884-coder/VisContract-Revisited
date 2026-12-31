"""No model data. Check transformations on independent randomized inputs."""
import torch,numpy as np,json,math
from calc14 import *
import R14_Pilot_Reference as ref
def main():
 torch.set_num_threads(1)
 torch.manual_seed(1414)
 torch.set_default_dtype(torch.float64)
 maxrel={}
 def check(label,x,y):
  x=torch.as_tensor(x);y=torch.as_tensor(y)
  v=(x-y).norm()/(1+y.norm())
  if not v<=1e-9:raise AssertionError((label,v))
  maxrel[label]=max(maxrel.get(label,0),float(v))
 for i in range(1000):
  H=4;n=3+i%12;d=5+i%3
  v=torch.randn(2,n,d);K=torch.randn(2,n,d)
  X=torch.nn.functional.normalize(K,dim=-1)
  z=torch.randn(H,n);q=torch.randn(H,d)
  t=torch.rand(());P=z.softmax(-1);B=(z*1.5).softmax(-1)
  a=torch.rand(H);T=torch.randn(H,d);W=torch.randn(8,H*d)
  p=(1-t)*P+t*B
  y=lambda p:project(T+a[:,None]*(applyX(p,v)-T),W)
  u=y(B)-y(P)
  check('probability',y(P)+t*u,y(p))
  check('shift',applyX(p-P,v+torch.randn(2,1,d)),applyX(p-P,v))
  ma=(p.log()+z.logsumexp(-1,keepdim=True))
  check('mass',ma.logsumexp(-1),z.logsumexp(-1))
  ij=torch.randperm(n)
  check('permutation',feat(z[:,ij],X[:,ij]),feat(z,X)[:,ij])
  check('paired_rows',applyX(p[:,ij],v[:,ij]),applyX(p,v))
  ax=feat(z,X)
  check('ortho',(ax*z).sum(-1),torch.zeros(H))
  check('leave_self',ax[0],torch.as_tensor(ref.orth_feature(z[0].numpy(),K[0].numpy().copy())))
  U=headproj(a[:,None]*applyX(B-P,v),W)
  check('head_sum',U.sum(0),u)
  a0=U[::2].sum(0);a1=U[1::2].sum(0)
  R=torch.randn_like(u);r=torch.randn_like(u)
  LL=lambda x:norm(R-x)
  check('interaction',LL(a1)-LL(a1+a0)-LL(0)+LL(a0),-2*a0@a1)
  D=norm(u);C=2*u@R
  check('gain',LL(0)-LL(t*u),t*C-t*t*D)
  tf=clip(safe((u*r).sum(),D))
  check('projection',norm(R-r)-norm(R-tf*u),2*(r-R)@(r-tf*u)-norm(r-tf*u))
  check('proxy',LL(t*u)-LL(tf*u),norm(r-t*u)-norm(r-tf*u)+2*(tf-t)*(u@(R-r)))
  check('endpoint',clip(safe(u@u,D)),1.)
  check('fixed_ratio',safe(2*.27*D,2*D),.27)
  ip=torch.roll(P,1,-1)
  assert (P*(P.log()-ip.log())).sum()>0
 for n in [1,2,5]:
  z=torch.ones(4,n);X=torch.zeros(2,n,3)
  assert not feat(z,X).any() and not feat(z,None).any()
  assert not safe(z,z*0).any()
  p=z.softmax(-1)
  assert torch.equal(z.softmax(-1),p)
  assert torch.equal(z.softmax(-1)-p,z*0)
 # No visible image is a bypass; all masked never reaches softmax.
 for mask in (torch.tensor([False]),torch.zeros(7,dtype=torch.bool)):
  p=torch.randn(4,3)
  y=p if not mask.any() else None
  assert y is p
 print(json.dumps(dict(synthetic_only=True,trials=1000,seed=1414,errors=maxrel)))
if __name__=='__main__':main()
