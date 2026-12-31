"""Teacher-anchored E4B geometry for the frozen GL/GG decision."""
from read15 import *
from geom15 import Geometry
from statistics import fmean,median
def aggregate(rows):
 out={}
 for key in ['joint','post','R','RV','postRV','pre']:
  out[key]={}
  for arm in ['LL','LG','GL','GG']:
   groups={}
   for x in rows:groups.setdefault(x['o'],[]).append(x['views'][arm][key])
   assert sorted(groups)==[5,11,17,23]
   out[key][arm]=fmean(fmean(v)for v in groups.values())
 for key in ['position','slope']:
  out[key]={}
  for arm in ['GL','GG']:
   groups={}
   for x in rows:groups.setdefault(x['o'],[]).append(x['inputs'][arm[-1]][key])
   out[key][arm]=fmean(fmean(v) for v in groups.values())
 return out
def teacher_geo(m,p,src,caps):
 gg=Geometry(m,p.full)
 for i in src.layers:
  q,k,v=caps[i];o=src.owner[i]
  K,V=src.KG[o];assert q.size(0)==1 and k.size(2)==q.size(2)
  fullk=torch.cat([K,k],dim=2)
  fullv=torch.cat([V,v],dim=2)
  mask=torch.zeros((1,1,1,fullk.size(2)),device=q.device,dtype=q.dtype)
  # Matched hidden states, explicitly reconstructed low readouts. Actual cast diagnostics
  # are taken separately on the native low carrier, not on this teacher geometry.
  left=src.KL[o][0][:,:,src.s:src.e];z=torch.cat((fullk[:,:,:src.s],left,k),dim=2)
  yd=lambda q,k: torch.nn.functional.scaled_dot_product_attention(q,k,fullv,scale=1.,enable_gqa=True).transpose(1,2)
  qt=q[:,:,-1:].to(fullk.dtype)
  assert torch.equal(qt.float(),q[:,:,-1:].float())
  yg=yd(qt,fullk)
  delta=center.local(qt,z,K[:,:,src.s:src.e],fullv,mask[...,src.e:],src.s,src.e,1.)[0]
  yl=(yd(qt,z).float()+delta.transpose(1,2)).bfloat16()
  gg(i,src,qt,fullk,fullv,mask,yl,yg)
 return gg.rows
def page(m,p,sh,teacher=None):
 seq=p.seq(0)
 z,caps=r.x.watch(p,seq,1,allread=True);z=z.reshape(-1)
 assert z.ndim==1 and len(caps)==42
 if teacher is not None:assert torch.equal(z,teacher)
 obj={}
 for view in ['actual','unit']:
  src=source(p,sh,view)
  geom=teacher_geo(m,p,src,caps)
  d=aggregate(geom)
  d['KL1']={};d['sequence']={}
  if teacher is None:
   _,ans,ref=r.older.raw_single(p,p.full,seq)
   for action,late in [('000',0),('111',1)]:
    pred=replay(p,src,seq,action,late)
    name='GG' if late else 'GL'
    d['KL1'][name]=kl(z,pred.z[0]);d['sequence'][name]=float(ref['ids']!=pred.ids)
  obj[view]=dict(means=d,rows=geom)
 return obj
def run(m,label):
 assert m.tag=='E'
 rows=[];cell='E_rot';tbl=old.tables[cell]
 guard()
 for j in range(12):
  t=r.clock();p,*_=old.cal_page(m,j)
  base=(G.D/G.rd(G.D/'calibration.lock.json')['cells'][cell]['file']).parent
  w=G.legal('E',j,True)
  inf=G.rd(G.fileok(base/f'i{j:02d}.json',tbl['pages'][j]))
  assert inf['src']==w['src']
  meta=inf['archive']['12']
  sh=r.Pack(r.readfile(base/'store'/str(j)/(meta['sha']+'.bin'),meta),meta,p,'rot')
  x=page(m,p,sh)
  rows.append(dict(j=j,archive_sha=meta['sha'],data=x,elapsed=r.clock()-t))
  print('CAL',j,round(r.clock()-t,2))
 allmeans={};choices={}
 for view in ['actual','unit']:
  allmeans[view]={};choices[view]={}
  for k in (*x[view]['means'],'median_KL1'):
   fn=median if k=='median_KL1' else fmean
   vals={a:fn(z['data'][view]['means'][k.replace('median_','')][a] for z in rows) for a in ('GL','GG')}
   allmeans[view][k]=vals;choices[view][k]='GL' if vals['GL']<=vals['GG']+1.e-9 else 'GG'
 put('public/'+label+'.json',dict(choice=choices['actual']['joint'],choices=choices,summary=allmeans,model=m.tag,rows=rows))
 print('locked decisions',choices)
