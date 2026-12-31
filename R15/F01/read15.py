"""Single-file C1 interventions. Last input token is the current prediction position."""
from common15 import *
from contextlib import contextmanager
kernel=r.mech.kernel
native=r.mech.base_apply
center=r.mech.center
def source(p,sh,view='actual'):
 m=p.model;tag=m.tag;pl=r.catalog(tag,'rot')
 g=pl['glob'];layout=pl['layouts']['12']
 fit=r.policy(old.tables[tag+'_rot'])
 assert fit[0,1]=={'E':1.75,'B':1.25,'Q':1.25}[tag] and fit[1,2]=={'E':1.25,'B':1.75,'Q':1.75}[tag]
 gv=fit[1,2] if view=='actual' else 1.
 G0=sh.blocks((g,g),(fit[0,1],gv))
 L=sh.blocks(((),g),(1.,gv))
 if view=='original':
  G0=[(k,p.full[i][1] if i in g else v) for i,(k,v) in enumerate(G0)]
  L=[(k,G0[i][1])for i,(k,_) in enumerate(L)]
 assert all(G0[i][1] is L[i][1] for i in range(len(L)))
 return NS(KG=G0,KL=L,s=p.s,e=p.start,owner=pl['owner'],layers=m.rule['full'],layout=layout,view=view)
def load(m,j,cal=False):
 tag=m.tag;cell=tag+'_rot'
 G.legal(tag,j,cal)
 if cal:
  p,*_=old.cal_page(m,j)
  from capture14 import raw_cal
  raw,digest=raw_cal(tag,j,'12')
  base=(G.D/G.rd(G.D/'calibration.lock.json')['cells'][cell]['file']).parent
  info=G.rd(G.fileok(base/f'i{j:02d}.json',old.tables[cell]['pages'][j]))['archive']['12']
  assert info['sha']==digest
  sh=r.Pack(raw,info,p,'rot')
  return p,sh,None
 st=old.GATE['primary'][tag][str(j)]
 rec=G.rd(G.fileok(G.D/'jobs'/st/f'i{j:02d}.json',old.GATE['source_sha'][tag][str(j)]))
 p,b,k=r.bind(m,j,st)
 assert rec['archive']==k and rec['src']==p.src
 bank=r.Bank(st,p,b,'rot')
 sh=bank.get('12')
 return p,sh,rec['cells'][cell]['records']
def unroll(p,src):
 # A clean carrier without a pointer to original K/V, teacher or labels.
 from capture14 import context
 return context(p.model,p.s,p.N,p.delta,p.src,src.KG,'12')
def variant(q,K,V,mask,kw,cn,orig,mod,i,omit,src,impl='res'):
 s,e=src.s,src.e;o=src.owner[i];scale=float(kw['scaling'])
 assert scale==1. and not kw.get('softcap') and not kw.get('dropout',0)
 al=src.KL[o][0][:,:,s:e]
 kl=torch.cat([K[:,:,:s],al,K[:,:,e:]],2)
 y,w=native(cn,orig,mod,i,q,kl,V,mask,kw.copy(),omit)
 if impl=='shift':
  bias,_,_=center.shifted(q,kl,K[:,:,s:e],s,e,mask,scale)
  args=kw.copy();args.pop('is_causal',None)
  return orig(mod,q,kl,V,bias,is_causal=False,**args)[0]
 delta,*_=center.local(q,kl,K[:,:,s:e],V,mask[...,e:],s,e,scale)
 return (y.transpose(1,2).float()+delta).to(q.dtype).transpose(1,2).contiguous()
class Switch:
 # Fitted V is always the true output; the candidate only changes attention.
 def __init__(self,src,flags='000',late=0,impl='res',observer=None):
  self.src=src;self.flags=flags;self.late=late;self.impl=impl;self.observer=observer
  self.past_only=False;self.changed=[];self.edits=0;self.endpoint=False;self.checked=0;self.calls=0;self.share={}
  assert src.layers==[5,11,17,23,29,35,41] and len(src.owner)==42
 def __call__(self,cn,orig,mod,i,q,K,V,mask,kw,omit):
  src=self.src
  if i not in src.layers:return native(cn,orig,mod,i,q,K,V,mask,kw,omit)
  assert q.size(0)==1 and mask[...,src.s:src.e].abs().amax()==0
  if self.endpoint:
   # Verify actual text states too, not just the visual source map.
   if i==23:self.share[23]=(K[:,:,src.e:].clone(),V[:,:,src.e:].clone())
   if i>23:
    assert src.owner[i]==23
    u,v=self.share[23]
    assert torch.equal(K[:,:,src.e:],u) and torch.equal(V[:,:,src.e:],v)
    self.checked+=1
  a,b,c=map(int,self.flags)
  late=i>=23
  prior=self.late if late else a
  curr=prior if self.past_only else (c if late else b)
  self.calls+=1
  yg,w=native(cn,orig,mod,i,q,K,V,mask,kw.copy(),omit)
  if not self.endpoint and self.observer is None and curr==1 and (prior==1 or q.size(2)==1):return yg,w
  yl=variant(q,K,V,mask,kw,cn,orig,mod,i,omit,src,self.impl)
  if self.endpoint and late:
   k=yg.size(1) if self.past_only else yg.size(1)-1
   if k>0:self.changed.append(int((yl[:,:k]!=yg[:,:k]).sum()))
  if self.observer is not None:self.observer(i,src,q,K,V,mask,yl,yg)
  if prior==curr:return (yg if curr else yl),w
  if q.size(2)==1:return (yg if curr else yl),w
  return torch.cat(((yg if prior else yl)[:,:-1],(yg if curr else yl)[:,-1:]),1).contiguous(),w
@contextmanager
def using(op):
 prev=kernel.apply
 kernel.apply=op
 try:yield
 finally:kernel.apply=prev
def replay(p,src,seq,flags,late=0,upto=None,force=None,capture=False,impl='res',observer=None,maxgen=24):
 m=p.model;h=unroll(p,src)
 assert len(seq)+p.start+24<m.rule['window']
 h.maxlen=len(seq);h.padding=torch.zeros(1,dtype=torch.long,device='cuda')
 h.padmask=torch.zeros((1,len(seq)),dtype=torch.bfloat16,device='cuda')
 data=torch.tensor([seq],dtype=torch.long,device='cuda');cache=None;past=0
 op=Switch(src,flags,late,impl,observer);op.endpoint=capture
 out=[];zs=[]
 # upto specifies the desired answer token, with the earlier tokens forced to the common prefix.
 n=maxgen if upto is None else len(upto)+1
 with using(op):
  for tick in range(n):
   op.past_only=upto is not None and tick<len(upto)
   z,cache=h.forward(data,cache,past)
   z=z[0,0].float()
   zs.append(z)
   if upto is not None and tick==len(upto):break
   if upto is not None:idx=upto[tick]
   else:
    idx=int(z.argmax())
    if force is not None and tick==force[0]:idx=force[1]
   out.append(idx)
   if idx in m.ends:break
   past+=data.size(1)
   data=torch.tensor([[idx]],device='cuda')
 assert op.calls==7*len(zs)
 return NS(ids=out,z=zs,op=op)
def kl(a,b):
 x=a.double().log_softmax(-1)
 return (x.exp()*(x-b.double().log_softmax(-1))).sum().item()
def margin(z,y):
 w=z.topk(2)
 return float(z[y]-w.values[int(int(w.indices[0])==y)])
def otherKL(y,teacher,z):
 assert teacher.shape==z.shape
 it=torch.arange(z.numel(),device=z.device)!=y
 p,q=teacher.double().softmax(-1)[y],z.double().softmax(-1)[y]
 tail=float(1-p)*kl(teacher[it],z[it])
 def ll(x):return torch.stack([x[y].double(),x[it].double().logsumexp(0)])
 bern=kl(ll(teacher),ll(z));full=kl(teacher,z)
 assert abs(full-tail-bern)<1.e-8*(1+full)
 return dict(teacher_p=float(p),p=float(q),top_margin=margin(z,y),tail=tail,bern=bern,KL=full,agrees=bool(int(z.argmax())==y))
