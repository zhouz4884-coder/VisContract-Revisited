"""Diagnostic beta controls on original E CAL12 and DEV48. No new-document access."""
from read15 import *
from geom15 import scores,weighted
import numpy as np
from statistics import fmean

class Probe(Switch):
 def __init__(self,src,beta=None):
  super().__init__(src,'000',0)
  self.beta=beta
 def __call__(self,cn,orig,mod,i,q,K,V,mask,kw,omit):
  x,w=super().__call__(cn,orig,mod,i,q,K,V,mask,kw,omit)
  if i!=23:return x,w
  assert x.shape[1]>1 and kw['scaling']==1
  s,e=self.src.s,self.src.e
  self.q=q[0,:,-1].clone().double().contiguous()
  self.k=self.src.KL[23][0][0,:,s:e];self.v=V[0,:,s:e]
  self.z=scores(self.q,self.k)
  tx=scores(self.q,torch.cat([K[0,:,:s],K[0,:,e:]],1))
  self.alpha=(scores(self.q,K[0,:,s:e]).logsumexp(-1)-tx.logsumexp(-1)).sigmoid()[:,None]
  if self.beta is None:return x,w
  delta=self.alpha*weighted((self.z*self.beta).softmax(-1)-self.z.softmax(-1),self.v)
  x=x.clone();x[0,-1]=(x[0,-1].double()+delta).bfloat16()
  return x,w
def test(p,src,beta=None,doublenorm=False):
 m=p.model;h=unroll(p,src)
 op=Probe(src,beta)
 module=m.lm.layers[23].post_attention_layernorm
 def pre(mod,args):
  v=args[0]
  if doublenorm:
   v=v.clone();v[:,-1]*=2
  op.written_in=v[0,-1].clone()
  return (v,)
 def post(mod,args,val):op.written_out=val[0,-1].clone()
 handles=[module.register_forward_pre_hook(pre),module.register_forward_hook(post)]
 try:
  with using(op):scores0=r.x.ready(h,p.seq(0))[0,0].clone()
 finally:
  for handle in handles:handle.remove()
 assert op.calls==7
 return scores0,op
def stats(z,tar,beta):

 y=beta*z
 logp=y-np.logaddexp.reduce(y,axis=-1,keepdims=True)
 q=np.exp(tar);t=np.exp(logp)
 diff=(t-q)*z
 avg=(t*z).sum(-1,keepdims=True)
 return np.array([(q*(tar-logp)).sum(-1).mean(),diff.sum(-1).mean(),(t*(z-avg)**2).sum(-1).mean()])
def solve(points):
 def agg(beta):return np.mean([stats(a,b,beta)for a,b in points],axis=0)
 a=.25;b=3.
 if agg(a)[1]>=0:return a,None
 if agg(b)[1]<=0:return b,None
 for i in range(49):
  mid=(a+b)/2
  if agg(mid)[1]<0:a=mid
  else:b=mid
 ot=(a+b)/2
 if ot<1+1.e-8 or agg(3.)[0]<=agg(1.)[0]:return ot,None
 ref=agg(1.)[0];a=ot;b=3.
 for i in range(49):
  mid=(a+b)/2
  if agg(mid)[0]<ref:a=mid
  else:b=mid
 root=(a+b)*.5;assert abs(agg(root)[0]-ref)<1e-9
 return ot,root
def init(m,j,cal):
 if cal:
  p,*_=old.cal_page(m,j)
  G.legal('E',j,True)
  cell='E_rot'
  base=(G.D/G.rd(G.D/'calibration.lock.json')['cells'][cell]['file']).parent
  inf=G.rd(G.fileok(base/f'i{j:02d}.json',old.tables[cell]['pages'][j]))
  assert inf['src']==p.src
  meta=inf['archive']['12']
  sh=r.Pack(r.readfile(base/'store'/str(j)/(meta['sha']+'.bin'),meta),meta,p,'rot')
  prev=None
 else:p,sh,prev=load(m,j)
 src=source(p,sh)
 ll,op=test(p,src)
 if prev is not None:assert ht(ll)==prev['E_rot.C1.GLOBAL.-.-.12.FIT.-.GL.res']['record']['sha'][0]
 qstar=scores(op.q,p.full[23][0][0,:,p.s:p.start]).log_softmax(-1)
 point=(op.z.cpu().numpy(),qstar.cpu().numpy())
 return p,src,ll,op,point
def dev(m,j,ot,root):
 start=r.clock()
 p,src,ll,op,point=init(m,j,False)
 ranking=ll.topk(2).indices.tolist()
 y1=int(ll.argmax());y2=next(k for k in ranking if k!=y1)
 assert ll[y1]>=ll[y2]
 best,_=solve([point])
 candidates=dict(anchor=1.,site=best,cal_opt=ot)
 if root is not None:candidates['equal']=root
 if .30<best<2.95:
  for sign,index in [(-1,'minus'),(1,'plus')]:
   for size in [25,50]:candidates[index+str(size)]=best+sign*size*.001
 def values(beta,double=False):
  o,t=test(p,src,beta,double)
  assert torch.equal(op.q,t.q) and torch.equal(op.alpha,t.alpha)
  kl0,der,var=stats(*point,beta)
  if beta==1. and not double:assert torch.equal(o,ll)
  return dict(beta=beta,kl=kl0,derivative=der,curvature=var,margin=float(o[y1]-o[y2]),
     base_top=bool(int(o.argmax())==y1),top2_other=bool(int(o.argmax()) not in (y1,y2)),
     top_gap=float(-torch.diff(o.topk(2).values)[0]),KLword_from_GL=kl(ll,o),logits_absmax=float((o-ll).abs().max()),
     norm_in=float((t.written_in.float()-op.written_in.float()).norm()),norm_out=float((t.written_out.float()-op.written_out.float()).norm()))
 v={n:values(beta) for n,beta in candidates.items()}
 v['radial']=values(1.,True)
 mod=m.lm.layers[23].post_attention_layernorm
 def exact(u,eps):
  a=u.float();return (a*(a.square().mean()+eps).pow(-.5)*mod.weight.float()).to(u.dtype)
 pre=op.written_in
 gap0=float((exact(2*pre,0.).float()-exact(pre,0.).float()).abs().max())
 epserr=float((exact(2*pre,mod.eps).float()-exact(pre,mod.eps).float()).norm())
 assert v["radial"]["norm_out"]==epserr and gap0==0.
 assert v["anchor"]["base_top"]
 if v["radial"]["norm_out"]==0:assert v["radial"]["logits_absmax"]==0.
 return dict(j=j,layer=23,results=v,topk_tie_reordered=(y1!=ranking[0]),eps0_error=gap0,eps=mod.eps,eps_effect=epserr,seconds=r.clock()-start,shape=list(op.z.shape))
def run(m,label):
 assert m.tag=='E'

 base=Z/'public'/label
 f=base/'cal.json';code=sha(Z/'eval15.py')
 if not f.exists():
  t=r.clock()
  pts=[init(m,j,True)[-1]for j in range(12)]
  ot,root=solve(pts)
  vals={n:np.mean([stats(*p,b)for p in pts],axis=0).tolist() for n,b in [('baseline',1.),('opt',ot),('right',root)] if b is not None}
  put(f,dict(beta=ot,equal=root,summary=vals,elapsed=r.clock()-t,code=code))
  print('cal done',ot,root)
  del pts
 obj=rd(f);assert obj['code']==code
 for j in range(48):
  fp=base/(f'{j:02d}.json')
  if fp.exists():assert rd(fp)['code']==code;continue
  result=dev(m,j,obj['beta'],obj['equal'])
  result['code']=code;put(fp,result)
  print('beta',j,round(result['seconds'],2))
