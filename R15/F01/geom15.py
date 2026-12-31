"""Matched-input V, mass and RMSNorm controls for E4B. No data lookup."""
from common15 import *
from capture14 import weighted,scores
def sq(x):return x.square().sum()
class Geometry:
 def __init__(self,m,bf):
  self.m=m;self.bf=bf;self.rows=[]
 @torch.no_grad()
 def __call__(self,i,src,q,K,V,mask,yL,yG):
  if len(self.rows)>=len(src.layers):return
  o=src.owner[i];s=src.s;e=src.e
  assert i==src.layers[len(self.rows)] and float(self.m.lm.layers[i].self_attn.scaling)==1.
  Q=q[0,:,-1,:].double().contiguous()
  z={k:scores(Q,M[o][0][0,:,s:e]) for k,M in [('L',src.KL),('G',src.KG),('F',self.bf)]}
  tv=V[0];v=tv[:,s:e];vb=self.bf[o][1][0,:,s:e]
  tex=scores(Q,torch.cat([K[0,:,:s],K[0,:,e:]],dim=1))
  tex+=torch.cat([mask[0,:,-1,:s],mask[0,:,-1,e:]],-1).double()
  a={k:(zz.logsumexp(-1)-tex.logsumexp(-1)).sigmoid()[:,None] for k,zz in z.items()}
  cond=weighted(tex.softmax(-1),torch.cat([tv[:,:s],tv[:,e:]],1))
  layer=self.m.lm.layers[i]
  attn=layer.self_attn
  W=attn.o_proj.weight.detach().double()
  assert attn.o_proj.bias is None
  norm=layer.post_attention_layernorm
  def actual(w):return norm(w.bfloat16()).double()
  def N(x):return x*(x.square().mean()+norm.eps).rsqrt()*norm.weight.double()
  def radial(x,y):return x/x.norm().clamp_min(1.e-30)*y.norm()
  p={k:v.log_softmax(-1) for k,v in z.items()}
  means={k:weighted(q.exp(),v)for k,q in p.items()}
  means['BF']=weighted(p['F'].exp(),vb)
  def mix(x,k):return cond+a[x]*(means[k]-cond)
  def out(x,k):return W@mix(x,k).flatten()
  obs={'l':i,'o':o,'views':{},'inputs':{},'rms_epsilon':norm.eps}
  cast={}
  for k,vv in [('L',yL),('G',yG)]:
   z0=vv[0,-1].flatten()
   c=attn.o_proj(z0[None,None])[0,0]
   cast[k]=c.double()
   obs['inputs'][k]=dict(alpha=float(a[k].mean()),position=float((p['F'].exp()*(p['F']-p[k])).sum(-1).mean()),slope=float(((p[k].exp()-p['F'].exp())*z[k]).sum(-1).mean()))
  for name in ['L','G']:
   ideal=out('F','BF')
   fixed=out(name,'BF')
   low=out(name,'F')
   for k in ['L','G']:
    v0=out(name,k);mm=mix(name,k)
    obj=dict(joint=float(sq(v0-ideal)),RV=float(sq(v0-fixed)),R=float(sq(v0-low)),post=float(sq(N(v0)-N(ideal))),
             pre=float(sq(mm-mix('F','BF'))),postRV=float(sq(N(v0)-N(fixed))),
             norm=float(v0.norm()),teacher_norm=float(ideal.norm()),cos=float(torch.nn.functional.cosine_similarity(v0,ideal,dim=0)),
             radial=float(sq(radial(ideal,v0)-ideal)),direction=float(sq(radial(v0,ideal)-ideal)),
             post_radial=float(sq(N(radial(ideal,v0))-N(ideal))),post_direction=float(sq(N(radial(v0,ideal))-N(ideal))))
    if name=='G':
     obj.update(pre_cast=float(sq(cast[k]-ideal)),post_cast=float(sq(actual(cast[k])-actual(ideal))),native_gap=float((v0-cast[k]).abs().max()))
    obs['views'][name+k]=obj
  # A common factor on every head's mass on both sides must multiply the matched error by r^2.
  err=0.
  for k in ['L','G']:
   u=W@(0.5*a['G']*(means[k]-means['BF'])).flatten()
   v0=obs['views']['G'+k]['RV']
   err=max(err,float(abs(sq(u)-.25*v0)/(1+v0)))
  assert err<1e-9
  obs['half_mass_error']=err
  self.rows.append(obs)
