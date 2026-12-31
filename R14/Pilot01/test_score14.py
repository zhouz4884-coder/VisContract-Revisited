"""Public unit tests, toy tensors only."""
import os
if os.name=='nt':
 os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
from evaluate14 import *
from fit14 import *
import calc14
def suite():
 torch.set_num_threads(1)
 torch.manual_seed(1414)
 torch.set_default_dtype(torch.float64)
 mx=0.
 for n in [1,2,17,267,3024]:
  for mode in range(4):
   H,h,d=8,2,22
   z=torch.randn(H,n);q=torch.randn(H,n)
   W=torch.randn(32,H*d)
   src={('V' if k=='F' else k):torch.randn(h,n,d).bfloat16() for k in VS}
   for k in ['K',*VS]:src['X'+k]=torch.nn.functional.normalize(torch.randn(h,n,d),dim=-1)
   a=torch.rand(H)
   p=z.softmax(-1)
   rh=a[:,None]*applyX(q.softmax(-1)-p,src['V'].double())
   lt=torch.randn(H)
   if mode==1:lt.fill_(-torch.inf)
   a=(z.logsumexp(-1)-lt).sigmoid()
   rh=a[:,None]*applyX(q.softmax(-1)-p,src['V'].double())
   x=NS(p=p,z=z,pf=q.softmax(-1),star=q,text=torch.randn(H,d),alpha=a,astar=a,logt=lt,vstar=torch.randn(H,d),base=torch.randn(H,d).bfloat16(),rh=rh,a=project(rh,W))
   if mode==1:x.text.zero_()
   th=torch.rand(8,2)*.12;th[0,1]=0
   pa=dict(beta=.75+torch.rand(H),b=torch.rand(()),scale=torch.tensor(1.),head=torch.rand(H),theta=th,Ebar=torch.rand(7),slope=torch.randn(7),center=torch.rand(7),alt=torch.rand(4,2))
   if mode==2:pa['beta'].fill_(1.)
   if mode==3:th.zero_()
   g=torch.stack([yfeat(z,src,k)for k in DIR])
   v=evaluate(x,W,src,g,pa)
   mx=max(mx,max(v['error'].values()))
   if mode==2:assert all(v['changed'][key]==0 for key in STATIC)
   if mode==3 and n>1:assert v['t']['SF']>1-1.e-9
 print(json.dumps(dict(shapes=5,cases=20,double_max_absolute_error=mx)))
if __name__=='__main__':suite()
