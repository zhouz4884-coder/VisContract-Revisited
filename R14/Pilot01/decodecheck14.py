"""Independent gross alignment test against the actual R12 decoder on every CAL column."""
from capture14 import old,raw_cal
from lock14 import Z,put,digest
from pack12 import scale
import view14,torch,json,sys,time
import numpy as np
def run(tag):
 torch.set_num_threads(1)
 torch.backends.cuda.matmul.allow_tf32=False
 rule=json.loads((Z/'private'/('weights_'+tag)/'weights.json').read_bytes())['rule']
 fit=old.r.policy(old.tables[tag+'_rot'])
 rows=[]
 for j in range(12):
  raw,sha=raw_cal(tag,j,'12')
  cols=view14.inspect_archive(raw,rule,'12',sha)
  info=json.loads((Z/'public'/'capA'/tag/f'{j:02d}.json').read_text())
  assert info['receipt']==sha
  checked=0
  for i,block in enumerate(cols):
   src=view14.source(raw,i,rule,torch.device('cuda'),'12',fit,sha,columns=cols,tag=tag,views=False)
   for t,(_,payload,h,d,b) in enumerate(block):
    g=fit[t,b] if i in rule['sources']['global'] else 1.
    alt=scale(payload,i,t,g,h,d,b,cols.s,cols.N,'rot',torch.device('cuda'))
    original=alt[0,:,cols.s:cols.s+cols.N]
    v=src['KV'[t]]
    assert v.dtype==torch.bfloat16 and torch.equal(original,v),(tag,j,i,t)
    checked+=v.numel()
  rows.append(dict(j=j,owners=len(cols),elements=checked))
 print(tag,len(rows),sum(x['elements']for x in rows))
 put('public/decode_'+tag+'.json',dict(model=tag,checked=rows,exact=True,implementation=digest(Z/'implementation.lock.json')))
if __name__=='__main__':run(sys.argv[1])
