"""R10 residual replay synthetic measurements only; no data, tag discovery, labels or disk writes."""
import torch,aa10_native as n,aa10_test as t,aa10 as a,aa10_endpoint as report
import torch.nn.functional as F
torch.set_num_threads(1);torch.manual_seed(6122811)
def orig(mod,q,k,v,mask,**kw):
 h=q.size(1)//k.size(1)
 return F.scaled_dot_product_attention(q,k.repeat_interleave(h,1),v.repeat_interleave(h,1),mask,scale=kw['scaling']).transpose(1,2).contiguous(),None
a._replay=lambda p,pk:t.Replay(p.model,pk)

import aa10_repair as rr
import aa10_repair_stats as stats
import copy,json,math
def exact():
 for h in (1,2):
  B,H,T,D=4,8,5,16
  q=torch.randn(B,H,T,D,dtype=torch.double)*.4
  s=4;e=17
  kj,v=[torch.randn(B,h,e+T,D,dtype=torch.double)for j in range(2)]
  ki=torch.randn(B,h,e-s,D,dtype=torch.double)
  ki[:2]=kj[:2,:,s:e]
  mask=torch.full((B,1,T,T),-torch.inf,dtype=q.dtype).triu_(1)
  mask[2:,:,:,0]=-torch.inf
  d,old,new,shift,_,_,_=rr._local(q,kj,ki,v,mask,s,e,.8,torch.float64)
  full=F.pad(mask,(e,0))
  mix=torch.cat((kj[:,:,:s],ki,kj[:,:,e:]),2)
  yj=rr.op.reference(q,kj,kj,v,full,s,e,.8)
  y=rr.op.reference(q,kj,mix,v,full,s,e,.8)
  for x in [d+yj,new,shift]:torch.testing.assert_close(x,y,rtol=1e-9,atol=1e-9)
  assert d[:2].abs().max()==0 and d[2:].abs().max()>0
 print('FP64 equality and no-op tests passed')
def synthetic_panel():
 audits={}
 for tag in 'BENM':
  p,z=t.page(tag)
  original=a.run_page(p,{'J':z},audit=False)
  for S in (1,12):
   result=rr.run_page(p,{'J':z},S=S,audit=True,orig=orig)
   b=result['layouts']['J']
   assert b['diagnostics']['local_ok']
   assert all(q['common_max']==0 for k,v in b['compare'].items()if 'native'in k or 'sham'in k for q in v.values())
   for route in ('residual','nshift'):
    assert any(b['diagnostics']['roles'][route+key]['maxima']['requested_heads']>0 for key in ('10','01'))
   assert json.dumps(result,allow_nan=False)
   if S!=1:continue
   # The CPU fixture has d=8 and H=4, and a separate synthetic checkpoint-map unit test.
   # Map only the metadata schema expected by the standalone real-checkpoint validator.
   schema=copy.deepcopy(b)
   for r in schema['diagnostics']['reads'].values():
    r.update(scale=1.,heads=8,dim=512 if tag in 'BE'else 256,gqa=[i*r['kv_heads']//8 for i in range(8)])
   ctl=stats._audit_layout(tag,schema,original['layouts']['J'])
   assert ctl['local'] and ctl['old'] and ctl['sham']
   altered=copy.deepcopy(schema)
   altered['diagnostics']['roles']['nshift00']['self_control']=False
   assert not stats._audit_layout(tag,altered,original['layouts']['J'])['local']
   rec=dict(layouts={x:copy.deepcopy(ctl)for x in 'JF'})
   wire={'results':{'1.25':{'layouts':{'J':b,'F':b}}},'qids':['test0','test1']}
   stats._scores(rec,wire,'1.25',lambda q,text:float(text=='14'))
   rows=[dict(rec,index=i,parent=str(i),sha=str(i))for i in range(48)]
   audits[tag]={'rows':{'1.25':rows},'endpoints':{'1.25':stats._grade(rows,True)}}
  print(tag,'explicit unpadded and batched replay passed')
 ans=stats._combined(audits)
 g=stats._gate(audits,ans)
 assert g['BE']['native_identified']and g['ALL']['native_identified']
 assert not g['BE']['H_supported']
 report=stats.markdown({'stats':ans,'gate':g,'endpoints':{t:v['endpoints']for t,v in audits.items()}})
 assert report and json.dumps(ans,allow_nan=False)
 audits['B']['endpoints']['1.25']['native_identified']=False
 assert 'ALL'not in stats._combined(audits)['1.25']['DEV']
 print('Synthetic statistics, grouping and endpoint failure guard passed')
if __name__=='__main__':
 exact();synthetic_panel()

