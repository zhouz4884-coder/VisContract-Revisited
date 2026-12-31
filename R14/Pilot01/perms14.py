"""Precompute deterministic P permutations from authorized CAL12 columns only."""
import numpy as np
from pathlib import Path
import sys, time, json, multiprocessing as mp, os, hashlib
from lock14 import Z,digest,put
import view14 as views
base=Z/'private'/'perms'
def prep(job):
 tag,j=job
 import base13b as old
 from capture14 import raw_cal
 raw,sha=raw_cal(tag,j,'12')
 rule=old.G.rd(old.G.fileok(old.G.A/old.G.old(tag)/'env.json',old.G.FROZEN[old.G.old(tag)+'/env.json']))['env']['prior']
 cols=views.inspect_archive(raw,rule,'12',sha)
 root=base/sha
 root.mkdir(exist_ok=True,parents=True)
 lev=views.bits.codebook(2)
 rr=[]
 for i,(_,v) in enumerate(cols):
  f=root/f'{i}.npy';receipt=root/f'{i}.json'
  if receipt.exists():
   q=json.loads(receipt.read_text());assert digest(f)==q['sha']
   rr.append(q);continue
  ids=views._fields(v,cols.s,cols.N,1,'cpu')[0]
  perm,rows,count=views._permute(lev[ids],sha,i)
  out=np.searchsorted(lev,perm).astype(np.uint8)
  assert np.array_equal(lev[out],perm)
  tmp=f.with_suffix('.temp')
  with tmp.open('wb') as g:np.save(g,out)
  os.replace(tmp,f)
  q=dict(sha=digest(f),rows=rows,count=count,inp=hashlib.sha256(lev[ids].tobytes()).hexdigest(),source=digest(Path(views.__file__)))
  put(receipt,q);rr.append(q)
 return dict(tag=tag,j=j,sha=sha,count=len(rr),N=cols.N,receipt=old.G.key(rr))
def saved(vals,sha,i):
 f=base/sha/f'{i}.npy';r=json.loads(f.with_suffix('.json').read_text())
 assert r['inp']==hashlib.sha256(vals.tobytes()).hexdigest() and digest(f)==r['sha']
 assert r['source']==digest(Path(views.__file__))
 return views.bits.codebook(2)[np.load(f,allow_pickle=False)],r['rows'],r['count']
if __name__=='__main__':
 import base13b as old
 import capture14
 import torch
 torch.set_num_threads(1)
 start=time.time()
 with mp.get_context('fork').Pool(8) as pool:
  results=[]
  for rec in pool.imap_unordered(prep,[(tag,j) for tag in 'BQ' for j in range(12)]):
   print('done',rec['tag'],rec['j'],round(time.time()-start,1))
   results.append(rec)
 put('private/perms/ready.json',results)
