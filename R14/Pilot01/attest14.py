"""Reconcile the blind CPU re-scoring of the two fixed decisions with the primary tables."""
from pathlib import Path
from statistics import fmean
import json,hashlib
import numpy as np
from reproduce14 import D,check,same
def validate():
 out={}
 detail=json.loads((D/'tables/audit_detail.json').read_bytes())
 for tag in 'BQ':
  raw=json.loads((D/'public'/f'retarget_{tag}.json').read_bytes())['rows']
  layers={'B':35,'Q':28}[tag]
  check(len(raw)==12*layers and {(r['j'],r['layer'])for r in raw}=={(j,k)for j in range(12)for k in range(layers)},tag)
  ref=max(r['err_reference'] for r in raw)
  err=max(abs(x) for r in raw for x in r['decode_sensitivity'])
  identity=max(max(abs(r['V']-r['K']-r['change_V']),abs(r['VA']-r['V']-r['change_mass'])) for r in raw)
  check(ref<1e-9 and identity<1e-9,'BF targets or equations inconsistent')
  table={}
  for k,field in [('K','L'),('V','RV'),('VA','RAV')]:
   original=detail[tag]['paired']['SS-SF_'+field]
   ix=['K','V','VA'].index(k)
   v=[fmean(x[k] for x in raw if x['j']==j) for j in range(12)]
   y=[fmean(x[k]-x['decode_sensitivity'][ix] for x in raw if x['j']==j)for j in range(12)]
   same(fmean(y),original['mean'])
   check(sum(q>1e-9 for q in y)==original['pos'],'counts')
   table[k]=dict(mean_cpu=fmean(v),mean_gpu=fmean(y),positive_cpu=sum(q>1e-9 for q in v),positive_gpu=sum(q>1e-9 for q in y),max_page_difference=max(abs(a-b)for a,b in zip(v,y)))
  out[tag]=dict(table=table,ref64_error=ref,site_sensitivity=err,identity_error=identity)
 return out
if __name__=='__main__':print(json.dumps(validate(),indent=1))
