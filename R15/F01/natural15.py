"""Locked task replay. No model-side answers or validation-time refits."""
from read15 import *
from path15 import grid,fork
import cal15, qread15, newpage15, capture14
from statistics import fmean
MAN='052110e79db1ce4fdee645db19f10714c280489e2d19b6721959b7f9efc225ee'
def qgeom(m,p,src,unit,c):
 z,states=capture14.capture(m,p.s,p.N,p.delta,p.src,src.KG,'12',p.seq(0))
 ref=capture14.references(states,p.full,p.s,p.N)
 data={}
 for name,carrier in [('actual',src),('unit',unit)]:
  rows=[]
  for i,(v,a) in enumerate(zip(states,ref)):
   w=m.lm.layers[i].self_attn.o_proj.weight.detach().double()
   val=carrier.KG[v['owner']][1][0,:,p.s:p.start].double()
   rows.append(qread15.calibrate_one(v['z'],a['zstar'],v['alpha'],v['text'],a['astar'],a['vstar'],w,val,
              torch.as_tensor(c['beta'][i],device='cuda',dtype=torch.double),c['t_equal'],c['scale'][i]))
  data[name]=dict(rows=rows,means={k:{a:fmean(y[a][k]for y in rows)for a in ('raw','half','full','equal')} for k in ['R','RV','RAV','KLpos']})
 return data,z
def qforward(p,src,cal,act,xk,seq):
 h=unroll(p,src)
 op=qread15.make(p.s,p.N,act,cal,view=src.view,device='cuda',xk=xk)
 with using(op):
  first,ans,tr=r.older.gen(h,p.model,[seq])
 return first[0],ans[0],tr[0]['ids'],op.audit()
def eforward(p,src,act,seq):
 assert act in ('GL','GG')
 y=replay(p,src,seq,'000'if act=='GL'else'111',int(act=='GG'))
 return y.z[0],p.model.answer(y.ids),y.ids,dict(calls=y.op.calls)
def predict(p,src,cal,action,xk=None):
 vals=[];toks=[];aud=[];z0=None
 for turn in [0,1]:
  seq=p.seq(0) if turn==0 else p.seq(1,vals[0]['text'])
  if action=='BF':
   z,ans,tr=r.older.raw_single(p,p.full,seq)
   a=tr['ids'];check=dict()
  elif p.model.tag=='E':z,ans,a,check=eforward(p,src,action,seq)
  else:z,ans,a,check=qforward(p,src,cal,action,xk,seq)
  assert p.model.answer(a)==ans and (ans['eos'] or len(a)==24)
  vals.append(ans);toks.append(a);aud.append(check)
  if turn==0:z0=z
 return NS(answers=[v['text']for v in vals],eos=[v['eos']for v in vals],ids=toks,diag=aud,first=z0)
def summarize(y,bf,sec):
 ch=otherKL(int(bf.first.argmax()),bf.first,y.first)
 return dict(cut1=int(not y.eos[0]),cut2=int(not y.eos[1]),same1=y.ids[0]==bf.ids[0],same2=y.ids[1]==bf.ids[1],
       KL1=ch['KL'],diagnostic=ch,steps=[len(a)for a in y.ids],seconds=sec,verify=y.diag)
def one(m,j,manifest,cal,am):
 t=r.clock()
 p,sh=newpage15.build(m,j,manifest)
 assert p.N>0
 base=source(p,sh);unit=source(p,sh,'unit')
 assert all(torch.equal(a[0],b[0])for a,b in zip(base.KG,unit.KG))
 prep=r.clock()-t
 ans={};obs={};b={}
 for nm in am:
  act=nm.replace('unit_','')
  src=unit if nm.startswith('unit_')else base
  t0=r.clock()
  features=None
  if act=='dKN':features=qread15.features(sh.raw,m.rule,r.policy(old.tables['Q_rot']))
  y=predict(p,src,cal,act,features)
  assert isinstance(y.answers,list)and len(y.answers)==2
  if act=='BF':teacher=y
  obs[nm]=summarize(y,teacher,r.clock()-t0)
  ans[nm]=y.answers;b[nm]=y
  del features
 if m.tag=='E':
  geom=cal15.page(m,p,sh,teacher.first)
  onegrid=grid(p,base,p.seq(0),[],b['GL'].first,b['GG'].first)
  split=fork(b['GL'].ids[0],b['GG'].ids[0])
  # Repeat the common prefix of the two actual branches without borrowing another branch's state.
  if split is not None and split>0:
   prefix=b['GL'].ids[0][:split]
   l=replay(p,base,p.seq(0),'000',0,upto=prefix)
   g=replay(p,base,p.seq(0),'111',1,upto=prefix)
   assert int(l.z[-1].argmax())==b['GL'].ids[0][split] and int(g.z[-1].argmax())==b['GG'].ids[0][split]
   atfork=grid(p,base,p.seq(0),prefix,l.z[-1],g.z[-1])
  elif split==0:atfork=onegrid
  else:atfork=None
  extra=dict(first=onegrid,split=atfork,fork=split)
 else:
  geom,z=qgeom(m,p,base,unit,cal)
  assert torch.equal(b['raw'].first,z)
  extra={}
  for view in ('','unit_'):
   n1=b[view+'half'];n2=b[view+'full']
   extra[view+'fork']=fork(n1.ids[0],n2.ids[0])
 return dict(j=j,model=m.tag,arms=obs,N=p.N,archive=sh.meta['sha'],archive_bytes=len(sh.raw),geom=geom,prep=prep,sec=r.clock()-t,peak=torch.cuda.max_memory_allocated(),**extra),dict(j=j,model=m.tag,arms=ans)
def run(m,label,lo,hi):
 lock=rd(Z/f'new_{m.tag}.lock.json')
 for f,h in lock['code'].items():assert sha(Z/f)==h,f
 assert sha(Z/'new15_hd_manifest.json')==MAN==lock['manifest']
 manifest=rd(Z/'new15_hd_manifest.json')
 assert len(manifest['rows'])==96
 cf=Z/'public'/f'{m.tag}_cal.json'
 assert sha(cf)==lock['calibration']
 cal=rd(cf);am=lock['arms']
 for j in range(int(lo),int(hi)):
  assert 0<=j<96
  pref=Z/'public'/label/f'{j:03d}.json'
  priv=Z/'private'/label/f'{j:03d}.json'
  if pref.exists():
   rec=rd(pref)
   assert sha(priv)==rec['answer_receipt'] and rec['lock']==sha(Z/f'new_{m.tag}.lock.json')
   continue
  torch.cuda.reset_peak_memory_stats()
  row,ans=one(m,j,manifest,cal,am)
  put(priv,ans)
  row.update(lock=sha(Z/f'new_{m.tag}.lock.json'),answer_receipt=sha(priv),input=manifest['rows'][j]['sha'])
  put(pref,row)
  print('GENERATED',m.tag,j,'rows',row['N'],'sec',round(row['sec'],1),'MiB',row['peak']>>20)
