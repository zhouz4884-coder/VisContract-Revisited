"""Replay R14 screening from anonymous retained sites. No inference imports."""
from lock14 import *
import R14_Gates as gate
import independent14 as second
import numpy as np,math,csv,io
def read(p):return json.loads(p.read_bytes())
def collapse(arm,values):
 if 'P' not in arm:return values[arm]
 return math.fsum(values[arm.replace('P',f'P{i}')] for i in (1,2,3))/3
def basevec(pages,field,names,ref=False):
 return {arm:np.array([math.fsum(collapse(arm,(r['second'] if ref else r)[field]) for r in rows)/len(rows) for rows in pages]) for arm in names}
def diff(a,b):
 D=np.stack([a[k]-b[k] for k in a])
 tests=[np.abs(D).max(),np.ptp(D,axis=0).max()]
 if 'FF' in a:tests.append(abs(sum((a[k]-b[k])*sg for k,sg in [('FS',1),('SF',1),('SS',-1),('FF',-1)])).max())
 return float(max(tests))
def load(tag,root):
 n={'B':35,'Q':28}[tag];pages=[[] for j in range(12)]
 lk=digest(Z/'implementation.lock.json')
 for i in range(n):
  raw=read(root/tag/f'sites{i:02d}.json')
  assert raw['lock']==lk and raw['layer']==i and len(raw['rows'])==12
  for j,r in enumerate(raw['rows']):
   assert r['j']==j and r['layer']==i and r['model']==tag and r['donor']!=j
   pages[j].append(r)
 return pages
def summarize(tag,pages):
 L=basevec(pages,'L',gate.LOSSES);L2=basevec(pages,'L',gate.LOSSES,True)
 KL=basevec(pages,'KLpos',gate.PRE+('dF',));K2=basevec(pages,'KLpos',gate.PRE+('dF',),True)
 rows=[r for group in pages for r in group]
 et=max(max(r['error']['t'],max(abs((r['t'][e+'F']-r['t'][e+'S'])-(r['second']['t'][e+'F']-r['second']['t'][e+'S'])) for e in 'SF')) for r in rows)
 tol=max(1e-7,10*et)
 metrics=dict(L=diff(L,L2),KLpos=diff(KL,K2))
 out=dict(j=list(range(12)),audit_ok=True,L={k:v.tolist() for k,v in L.items()},KLpos={k:v.tolist() for k,v in KL.items()},err=metrics)
 info=dict(absolute_step_error=et,step_threshold=tol,sites=len(rows))
 for e in 'SF':
  def changed(r):
   return r['valid'][e+'S'] and r['valid'][e+'F'] and abs(r['t'][e+'S']-r['t'][e+'F'])>tol
  def nd(use2):
   return np.array([math.fsum((t['L'][e+'S']-t['L'][e+'F']) if changed(r) else 0 for r in group for t in [r['second'] if use2 else r])/len(group) for group in pages])
  a=nd(False);b=nd(True)
  out['nd'+e]=a.tolist()
  metrics['L']=max(metrics['L'],float(abs(a-b).max()))
  info['nd_count_'+e]=sum(changed(r) for r in rows)
 assert max(metrics.values())<1e-9 and et<1e-8
 info['err']=metrics
 return out,info
def audit(tag,train,sites):
 folder=Z/'public'; lk=digest(Z/'implementation.lock.json')
 meta=[]
 for j in range(12):
  p=read(folder/'capA'/tag/f'{j:02d}.json')
  assert p['lock']==digest(Z/'design.lock.json') and p['equal_bytes_12_21'] and p['payload_equality']
  assert p['exact']<1e-9
  if j<2:
   q=read(folder/'crossA'/tag/f'{j:02d}.json')
   assert all(p[k]==q[k] for k in ('input','output','queries','N','receipt'))
   assert q['checks']['donor_removed'] and p['checks']['donor_removed']
  meta.append(p)
 assert len(set(r['receipt'] for r in meta))==12
 def donor(j,omit):
  return min((i for i in range(12) if i!=j and i!=omit),key=lambda i:(abs(meta[j]['N']-meta[i]['N']),meta[i]['receipt']))
 maxpg=0; minchange=1.
 for j,rows in enumerate(sites):
  p=read(folder/train/tag/f'params_{j}.json')
  assert p['fold']==j and p['implementation']==lk and len(p['params'])==len(rows)
  for r,fit in zip(rows,p['params']):
   assert fit['train']==[k for k in range(12) if k!=j]
   assert fit['donors']==[donor(k,j) for k in fit['train']] and r['donor']==donor(j,j)
   for side in ['head_diag','addr_diag']:
    assert fit[side]['converged']
    maxpg=max(maxpg,fit[side]['projected_grad_inf'])
 for i in range(len(sites[0])):
  p=read(folder/train/tag/f'layer{i:02d}.json')
  assert p['implementation']==lk and p['layer']==i and len(p['view'])==12
  for j,entry in enumerate(p['view']):
   v=entry['physical']
   assert v['sha']==meta[j]['receipt'] and v['owner']==p['owner'] and v['N']==meta[j]['N']
   for k in range(1,4):
    assert v[f'P{k}']['seed']==1400+k
    minchange=min(minchange,v[f'P{k}']['row_change_rate'])
   assert {y['donor_sha'] for y in entry['mismatch']}=={meta[donor(j,t)]['receipt']for t in range(12)}
   assert all(y['sha']==v['sha'] and y['changed']>0 for y in entry['mismatch'])
 assert minchange>0 and maxpg<=1e-7
 return dict(ctrl_pg=maxpg,min_P_changed_rows=minchange,parents=12,cross_gpu=2,no_donor_replays=2)
def execute(train='fitA',test='evalA',save='resultsA'):
 screen=dict(schema='r14-cal-v1',models={})
 info={}
 for tag in 'BQ':
  p=load(tag,Z/'public'/test)
  a=audit(tag,train,p)
  screen['models'][tag],info[tag]=summarize(tag,p)
  info[tag].update(a)
 g=gate.screen(screen)
 c=second.check(screen,g)
 root=Z/save
 put(root/'cal_screen.json',screen);put(root/'audit.json',info)
 put(root/'cal_gate.json',g);put(root/'independent.json',c)
 print(g['status'],g.get('selected'),g.get('need_word'))
if __name__=='__main__':execute(*sys.argv[1:])
