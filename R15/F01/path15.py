"""Eight-way factual counterfactual comparison in one model. No string or word id in public records."""
from read15 import *
from geom15 import Geometry
from itertools import product
def item(z,pair,ab):
 g,h=pair;u,v=ab;top=int(z.argmax())
 return dict(margin=float(z[g]-z[h]),fork_margin=float(z[v]-z[u]),winner=('both' if top==u==v else 'L' if top==u else 'G' if top==v else 'other'),same_top=bool(top==g),gap=float(-torch.diff(z.topk(2).values)[0]))
def grid(p,src,seq,prefix,L,U):
 ys={}
 for k in ('000','001','010','011','100','101','110','111'):
  y=replay(p,src,seq,k,0,upto=prefix,capture=True)
  assert y.op.checked==3*len(y.z)
  ys[k]=y.z[-1]
 pos=ys['000'].topk(2).indices.tolist()
 ab=(int(L.argmax()),int(U.argmax()))
 late=[]
 for code in ['000','111']:
  counter=replay(p,src,seq,code,1,upto=prefix,capture=True)
  assert counter.op.checked==3*len(counter.z)
  count=sum(counter.op.changed)
  diff=float((ys[code]-counter.z[-1]).abs().max())
  assert count>0 and diff==0,(code,'late_control',len(prefix),count,diff)
  late.append([count,diff])
 assert torch.equal(ys['000'],L) and torch.equal(ys['111'],U),('same-history endpoint mismatch',len(prefix),[(float((ys[k]-v).abs().max()),int(ys[k].argmax()==v.argmax()))for k,v in [('000',L),('111',U)]])
 return dict(controls=late,arms={k:item(z,pos,ab)for k,z in ys.items()},same=ab[0]==ab[1],prefix_length=len(prefix))
def fork(a,b):
 return next((k for k,(i,j)in enumerate(zip(a,b)) if i!=j),None)
def record_answer(m,ids):
 z=m.answer(ids)
 return dict(text=z['text'],eos=z['eos'])
def path_one(p,sh,history=None,do_force=True,extra=True):
 m=p.model;seq=p.seq(0)
 src=source(p,sh)
 assert src.layers==[5,11,17,23,29,35,41] and [src.owner[i]for i in src.layers]==[5,11,17,23,23,23,23]
 obs=Geometry(m,p.full)
 A=replay(p,src,seq,'000',0,observer=obs)
 B=replay(p,src,seq,'111',1)
 assert len(obs.rows)==7
 teacher,bf,trace=r.older.raw_single(p,p.full,seq)
 if history is not None:
  for arm,y in [('GL',A),('GG',B)]:
   ref=history[f'E_rot.C1.GLOBAL.-.-.12.FIT.-.{arm}.res']['record']
   assert ref['hist'][0]==G.key(seq)
   assert ref['sequence'][0]['ids']==y.ids,(arm,'ids',fork(ref['sequence'][0]['ids'],y.ids))
   assert ref['sha'][0]==ht(y.z[0]),(arm,'hash')
   assert abs(ref['kl64'][0]-kl(teacher,y.z[0]))<1e-6
  assert trace['ids']==history['E_rot.A.GLOBAL.-.-.BF.BF.00.-.native']['record']['sequence'][0]['ids']
 t=int(teacher.argmax())
 k=fork(A.ids,B.ids)
 assert (k is None)==(A.ids==B.ids)
 r0=dict(prompt_length=len(seq),layout_bytes=len(sh.raw),orig_verified=history is not None,first=grid(p,src,seq,[],A.z[0],B.z[0]),geom=obs.rows,
        word={'GL':otherKL(t,teacher,A.z[0]),'GG':otherKL(t,teacher,B.z[0])},fork=k,
        whole_l_bf=A.ids==trace['ids'],whole_g_bf=B.ids==trace['ids'],nvis=p.N)
 # Force the alternative's choice for exactly one token. Subsequent steps use the original regime.
 turns={'GL':A.ids,'GG':B.ids,'BF':trace['ids']}
 if k is not None:
  assert A.ids[:k]==B.ids[:k]
  r0['split']=r0['first'] if k==0 else grid(p,src,seq,A.ids[:k],A.z[k],B.z[k])
  if do_force:
   r0['force']={}
   for name,code,v,xx,yy in [('GLtoGG','000',0,A,B),('GGtoGL','111',1,B,A)]:
    forced=replay(p,src,seq,code,v,force=(k,yy.ids[k]))
    assert torch.equal(forced.z[k],xx.z[k]) and forced.ids[:k+1]==yy.ids[:k+1]
    r0['force'][name]=dict(exact_other=forced.ids==yy.ids,same_after=forced.ids[k+1:]==xx.ids[k+1:],steps=len(forced.ids))
    turns[name]=forced.ids
 if extra:
  r0['V']={}
  for bg in ('unit','original'):
   src2=source(p,sh,bg)
   alt=Geometry(m,p.full)
   la=replay(p,src2,seq,'000',0,upto=[],observer=alt).z[0]
   gb=replay(p,src2,seq,'111',1,upto=[]).z[0]
   pair=A.z[0].topk(2).indices.tolist()
   ab=[int(A.z[0].argmax()),int(B.z[0].argmax())]
   r0['V'][bg]=dict(geometry=alt.rows,GL=item(la,pair,ab),GG=item(gb,pair,ab),KL=[kl(teacher,la),kl(teacher,gb)],same=bool(la.argmax()==gb.argmax()))
 return r0,{k:record_answer(m,a)for k,a in turns.items()}
def run(m,label,phase):
 assert m.tag=='E' and phase in ('smoke','rest','all')
 order=[13,39,2]+[i for i in range(48) if i not in [13,39,2]]
 if phase=='smoke':order=order[:3]
 if phase=='rest':order=order[3:]
 code={n:sha(Z/n)for n in ['path15.py','read15.py','common15.py','geom15.py','design.zh.md']}
 for j in order:
  f=Z/'public'/label/f'{j:02d}.json'
  if f.exists():
   assert rd(f)['code']==code;continue
  start=r.clock()
  p,sh,oldrec=load(m,j)
  obj,priv=path_one(p,sh,oldrec)
  private=Z/'private'/label/f'{j:02d}.json'
  put(private,priv)
  obj.update(j=j,code=code,sec=r.clock()-start,archive=sh.meta['sha'],answer_receipt=sha(private))
  put(f,obj)
  print('E4B',j,'s',round(obj['sec'],2),'fold',phase,'OK')
