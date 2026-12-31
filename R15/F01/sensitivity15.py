"""Post hoc sensitivity only. Do not replace the frozen two-contrast primary family."""
from pathlib import Path
import sys,json,csv,hashlib
import numpy as np
from verify_new15 import collect,paired,same
Z=Path(__file__).resolve().parent/'public'
def calc():
 z=json.loads((Z/'new_stats.json').read_bytes())
 with (Z/'new_scores.csv').open(encoding='utf8')as f:
  arms=collect(list(csv.DictReader(f)))
 main,extra=paired(arms['E'],arms['Q'],z['selected'])
 assert len(extra)==67
 x=np.stack([a[:,0]for a in extra.values()],axis=1)
 mu=x.mean(axis=0)
 ids=np.random.default_rng(150115).integers(0,96,size=(50000,96),dtype=np.int64)
 assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==z['primary']['sha256_indices']
 dist=np.vstack([x[ix].mean(1) for ix in np.array_split(ids,100)])
 sd=dist.std(0,ddof=1)
 valid=(np.ptp(x,axis=0)>0)&(sd>1e-12)
 q=float(np.quantile(np.max(abs((dist[:,valid]-mu[valid])/sd[valid]),axis=1),.95))
 ans={}
 for i,n in enumerate(extra):
  assert abs(mu[i]-z['secondary'][n]['U']['mean'])<1.e-9
  ans[n]=dict(mean=float(mu[i]),ordinary95=np.percentile(dist[:,i],[2.5,97.5]).tolist(),simultaneous95=[float(mu[i]-q*sd[i]),float(mu[i]+q*sd[i])] if valid[i] else None)
 return dict(post_hoc=True,label='All 67 descriptive U contrasts. Not confirmatory or a replacement for the two primary comparisons.',critical=q,columns=ans)
if __name__=='__main__':
 d=calc()
 if '--write'in sys.argv:
  with (Z/'sensitivity.json').open('x',encoding='utf8')as f:json.dump(d,f,allow_nan=False,indent=1)
 else:same(d,json.loads((Z/'sensitivity.json').read_bytes()))
 print('PASS 67 exploratory, simultaneous U contrasts')
