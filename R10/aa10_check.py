"""Extra CPU-only tests for the native shift route and independent endpoint decisions."""
import torch,aa10_native as n,aa10_test as t,aa10 as a,aa10_endpoint as report
import torch.nn.functional as F
torch.set_num_threads(1);torch.manual_seed(6122811)
def orig(mod,q,k,v,mask,**kw):
 h=q.size(1)//k.size(1)
 return F.scaled_dot_product_attention(q,k.repeat_interleave(h,1),v.repeat_interleave(h,1),mask,scale=kw['scaling']).transpose(1,2).contiguous(),None
a._replay=lambda p,pk:t.Replay(p.model,pk)
import copy,json
score=lambda qid,text:float(text=='8')
for tag in 'BNEM':
 p,z=t.page(tag)
 base=a.run_page(p,{'J':z,'F':z},audit=True)
 for dtype in ('fp32','bf16'):
  out=n.run_page(p,{'J':z,'F':z},orig=orig,audit=True,mask_dtype=dtype)
  b=out['layouts']['J']['diagnostics']
  print(tag,dtype,b['local_ok'],b['native_zero_exact'],b['maxima'])
  assert b['local_ok'] and b['native_zero_exact']
  stats=report.summary([report.page(base,['a','b'],score,out)])
  assert stats['layouts']['J']['nshift']['status']=='CLOSED_NATIVE'
  assert stats['effects']['U']['nshift']['H']==0
  json.dumps(stats,allow_nan=False)
  bad=copy.deepcopy(out)
  bad['layouts']['J']['answers']['nshift00']['sequence']['first']['ids'][0]+=1
  reject=report.summary([report.page(base,['a','b'],score,bad)])
  assert reject['layouts']['J']['nshift']['status']=='UNRESOLVED'
  assert reject['layouts']['F']['nshift']['status']=='CLOSED_NATIVE'
  fail=copy.deepcopy(out);fail['layouts']['J']['diagnostics']['native_zero_exact']=False
  assert report.summary([report.page(base,['a','b'],score,fail)])['layouts']['J']['nshift']['status']=='UNRESOLVED'
 legacy=a.run_page(p,{'J':z},scope='private',legacy=True,audit=True)
 s=report.summary([report.page(legacy,['a','b'],score)])
 assert 'legacy'in s and 'U'not in s['effects']
 print(tag,'reports, token and sham rejection checks passed')

