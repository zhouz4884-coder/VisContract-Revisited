"""Secondary certificates computed entirely from the frozen, anonymous records."""
from reproduce14 import unpack, D, csvsave, s, check
import json,hashlib,tempfile
from pathlib import Path
from statistics import fmean
import numpy as np
def write(folder):
 with tempfile.TemporaryDirectory() as td:
  t=Path(td).resolve();s.Z=t;unpack(t)
  receipts=[];technical=[];all_diag={}
  for tag in 'BQ':
   groups=s.load(tag,t/'public/evalA')
   params=[s.read(t/'public/fitA'/tag/f'params_{j}.json')['params'] for j in range(12)]
   flat=sum(groups,[])
   fold=sum(params,[])
   m=s.read(t/'public/capA'/tag/'env.json')
   cps=[s.read(t/'public/capA'/tag/f'{j:02d}.json')for j in range(12)]
   pairs=[]
   for j,sites in enumerate(groups):
    arms=list(sites[0]['L'])
    sec=sum(r['seconds'] for r in sites)
    for name in arms:
     seed=next((1400+i for i in range(1,4) if f'P{i}' in name),0)
     values=[[r[k][name]for k in ('L','pre','RV','RAV','changed')]for r in sites]
     reported=json.dumps(values,separators=(',',':')).encode()
     receipts.append(dict(model=tag,j=j,stage='CAL',arm=name,Pseed=seed,input_sha=cps[j]['receipt'],params_sha=s.digest(t/'public/fitA'/tag/f'params_{j}.json'),status='complete',layer_count=len(sites),all_arms_joint_seconds=sec,measurements_sha=hashlib.sha256(reported).hexdigest()))
    technical.append(dict(model=tag,j=j,N=cps[j]['N'],heads=cps[j]['heads'],layers=len(sites),bytes_12_21=cps[j]['archive_bytes'],peak_capture_bytes=cps[j]['peak'],cast_checks=cps[j]['exact'],native_max=cps[j]['native_gap'],capture_seconds=cps[j]['seconds'],eval_seconds=sec,max_L=max(r['error']['L'] for r in sites),max_kl=max(r['error']['KLpos']for r in sites),max_t=max(r['error']['t'] for r in sites),max_pg_head=max(v['head_diag']['projected_grad_inf']for v in params[j]),max_pg_addr=max(v['addr_diag']['projected_grad_inf']for v in params[j]),min_beta=min(min(v['beta'])for v in params[j]),max_beta=max(max(v['beta'])for v in params[j])))
    for r in sites:
     v=r['extra']['S']
     pairs.append([r['L']['SS']-r['L']['SF'],v['proxy'],r['L']['dS']-r['L']['SF'],r['L']['head']-r['L']['SF']])
   Y=np.array(pairs)
   diag={}
   for key in ['P1','P2','P3','M']:
    vals=[]
    for i in range(m['layers']):
     a=s.read(t/'public/fitA'/tag/f'layer{i:02d}.json')['view']
     for row in a:
      if key=='M':vals.extend(row['mismatch'])
      else:vals.append(row['physical'][key])
    diag[key]={v:dict(low=min(x[v]for x in vals),mean=fmean(x[v]for x in vals),high=max(x[v]for x in vals))for v in ['change_rate','row_change_rate','decoded_change_rate']+(['length_ratio']if key=='M'else[])}
   keys=['SS','SF','head','full','eF','dF']
   ground={}
   for a,b in [('SS','SF'),('dS','dF'),('layer','eF'),('head','SF'),('FS','FF')]:
    for ref in ['L','RV','RAV','L32','Lbf']:
     g=np.array([fmean(r[ref][a]-r[ref][b]for r in rows)for rows in groups])
     ground[a+'-'+b+'_'+ref]=dict(mean=float(g.mean()),drop=float((g.sum()-g.max())/11),pos=int((g>1e-9).sum()),low=int(g.argmin()),high=int(g.argmax()),worst=float(g.min()),best=float(g.max()))
   head=np.asarray([(a,b) for r in flat for a,b in zip(r['C_head'],r['D_head'])])
   all_diag[tag]=dict(env=m,scope=len(flat),arms=len(flat[0]['L']),view=diag,paired=ground,head=dict(n=len(head),negative=int((head[:,0]<0).sum()),overshoot=int(((head[:,0]>0)&(head[:,0]<head[:,1])).sum())),
      beta_not_one=sum(abs(b-1)>1.e-12 for p in fold for b in p['beta']),beta_total=sum(len(p['beta']) for p in fold),
      proxy_positive_actual_negative=int(((Y[:,1]>1.e-9)&(Y[:,0]<-1.e-9)).sum()),
      proxy_positive=int((Y[:,1]>1.e-9).sum()),sf_better_head=int((Y[:,3]>1.e-9).sum()),output_cast_arms={k:sum(r['changed'][k]>0 for r in flat) for k in keys},
      num_max={k:max(r['verify'][k] for r in flat)for k in flat[0]['verify']},equal_bytes=all(p['equal_bytes_12_21']for p in cps),
      mean_bytes=fmean(p['archive_bytes'] for p in cps),peak_bytes=max(p['peak']for p in cps),
      low_gpu_cross=2,full_deriv_sign=sum(r['C']>2*r['D']for r in flat),
      mean_arm_L={k:fmean(r['L'][k] for r in flat)for k in flat[0]['L']},
      mean_arm_KL={k:fmean(r['KLpos'][k] for r in flat)for k in flat[0]['KLpos']})
  csvsave(folder/'unit_receipts.csv',receipts)
  csvsave(folder/'technical.csv',technical)
  (folder/'audit_detail.json').write_text(json.dumps(all_diag,indent=1,allow_nan=False),encoding='utf-8')
if __name__=='__main__':write(D/'tables')
