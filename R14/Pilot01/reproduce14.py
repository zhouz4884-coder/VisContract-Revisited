"""Rebuild the pilot's paired metrics. Public read-only by default."""
import argparse,csv,hashlib,json,math,os,sys,tempfile,subprocess,shutil,zipfile
from pathlib import Path
from statistics import fmean
import numpy as np
import screen14 as s
import R14_Gates as gates
import independent14
D=Path(__file__).resolve().parent
def check(ok,msg):
 if not ok:raise ValueError(msg)
def same(v,w,at='root'):
 if isinstance(v,dict):
  check(set(v)==set(w),at)
  for k in v:same(v[k],w[k],at+'/'+str(k))
 elif isinstance(v,(tuple,list)):
  check(len(v)==len(w),at)
  for k,(a,b) in enumerate(zip(v,w)):same(a,b,at+'/'+str(k))
 elif type(v) in (int,float):
  check(abs(v-w)<1e-11*(1+abs(w)),(at,v,w))
 else:check(v==w,at)
def csvsave(f,rows):
 with f.open('w',encoding='utf-8',newline='')as o:
  a=csv.DictWriter(o,list(rows[0]),lineterminator='\n')
  a.writeheader();a.writerows(rows)
def unpack(t):
 idx=s.read(D/'observations.json')
 check(s.digest(D/'observations.zip')==idx['sha256'],'grouped measurements SHA')
 with zipfile.ZipFile(D/'observations.zip') as z:
  check(len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(idx['files']),'archive index')
  for n,h in idx['files'].items():
   f=t/n;check(f.resolve().is_relative_to(t) and f.suffix=='.json','relative JSON only')
   b=z.read(n);check(hashlib.sha256(b).hexdigest()==h,n)
   f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(b)
 for name in ('design.lock.json','implementation.lock.json'):
  shutil.copyfile(D/name,t/name)
def mean(rows,k):
 return float(fmean(y[k]for y in rows))
def comp(values,eps=1.e-9):
 a=np.array(values)
 return dict(mean=float(a.mean()),drop=float((a.sum()-a.max())/11),wins=int(sum(a>eps)),ties=int(sum(abs(a)<=eps)),losses=int(sum(a<-eps)),least=float(a.min()),best=float(a.max()))
def armval(rows,field,k):
 return fmean(s.collapse(k,r[field])for r in rows)
def compare(pages,e,metric='L'):
 return [armval(g,metric,e+'S')-armval(g,metric,e+'F') for g in pages]
def data(t,tag,pages,info):
 rows=sum(pages,[])
 table=[];gate={}
 for j,group in enumerate(pages):
  for k in gates.LOSSES:
   row=dict(model=tag,j=j,arm=k)
   for col in ['L','pre','Lraw','RV','RAV','L32','Lbf','changed']:
    row[col]=armval(group,col,k)
   for col in ['KLpos','TV','KLpos_mass','TV_mass']:
    row[col]=armval(group,col,k) if k in gates.PRE+('dF',) else ''
   table.append(row)
 means=[]
 for k in gates.LOSSES:
  grp=[r for r in table if r['arm']==k]
  means.append(dict(model=tag,arm=k,**{col:mean(grp,col) if grp[0][col]!='' else '' for col in list(grp[0])[3:]}))
 contrast=[]
 for a,b in [('layer','oracle'),('head','oracle'),('raw','head'),('SS','SF'),('FS','FF'),('dS','SF'),('dF','FF'),('SM','SF'),('SP','SF'),('head','SF'),('head','dF'),('dKN','dF'),('dK','dF'),('head','eF'),('layer','eF'),('eK','eF'),('eS','eF'),('eM','eF'),('eP','eF')]:
  for col in ['L','pre','Lraw','RV','RAV','L32','Lbf']:
   gain=[armval(g,col,a)-armval(g,col,b) for g in pages]
   contrast.append(dict(model=tag,reference=a,candidate=b,metric=col,**comp(gain)))
   gate[a+'-'+b+'_'+col]=comp(gain)
 for a in ('raw','full','dS','dP','dM','dK','dKN'):
  for col in ('KLpos','TV'):
   gain=[armval(g,col,a)-armval(g,col,'dF') for g in pages]
   contrast.append(dict(model=tag,reference=a,candidate='dF',metric=col,**comp(gain)))
   gate[a+'-dF_'+col]=comp(gain)
 extra={};detail=[]
 for e in 'SF':
  valid=[r for r in rows if r['valid'][e+'S'] and r['valid'][e+'F']]
  d=info['step_threshold']
  diff=lambda r:abs(r['t'][e+'S']-r['t'][e+'F'])>d
  raw=lambda r:abs(r['rawstep'][e+'S']-r['rawstep'][e+'F'])>d
  extra[e]=dict(total=len(rows),valid=len(valid),fallback=len(rows)-len(valid),different=sum(map(diff,valid)),raw_changed=sum(map(raw,valid)),clipped_hidden=sum(raw(r) and not diff(r) for r in valid),same_endpoint=sum(r['t'][e+'F']==r['t'][e+'S'] and r['t'][e+'F'] in (0,1) for r in valid),fallback_changed=sum(map(diff,rows))-sum(map(diff,valid)),bf_changed=sum(r['extra'][e]['bf_change'] for r in rows),**{k:mean([r['extra'][e]for r in rows],k) for k in rows[0]['extra'][e] if k!='bf_change'})
  for j,g in enumerate(pages):
   v=dict(model=tag,j=j,est=e,sites=len(g),n_diff=sum(diff(r) and r['valid'][e+'S'] and r['valid'][e+'F']for r in g))
   v.update({k:mean([r['extra'][e] for r in g],k) for k in g[0]['extra'][e]})
   detail.append(v)
  m=extra[e];check(abs(m['actual']-m['proxy']-m['alignment'])<1e-10 and abs(m['direct']-m['repair']+m['discard'])<1e-10,'two identities')
 diag=dict()
 for k in rows[0]['background']:
  a=np.array([r['background'][k] for r in rows]);on0=a[:,3]>1e-7;on1=a[:,4]>1e-7
  den=np.array([r['scale']for r in rows]) if k.startswith('post') else 1.
  diag[k]=dict(n=len(a),off_to_on=int(sum(~on0&on1)),on_to_off=int(sum(on0&~on1)),maxabsinteraction=float(abs(a[:,2]).max()),moved_minus_refit=float((a[:,8]/den).mean()),refit0_gain=float((a[:,9]/den).mean()),refit1_gain=float((a[:,10]/den).mean()))
 fixed={k:fmean(r['L'][k] for r in rows)for k in rows[0]['L'] if k.startswith('freeze_') or any(n in k for n in ('P1','P2','P3'))}
 diag['clipping']={k:sum(r['rawstep'][k]<0 or r['rawstep'][k]>1 for r in rows) for k in rows[0]['rawstep']}
 diag['max_error']={k:max(r['error'][k]for r in rows)for k in rows[0]['error']}
 diag['numeric']={k:max(r['verify'][k]for r in rows)for k in rows[0]['verify']}
 diag['boundary']=dict(negative=sum(r['C']<0 for r in rows),overshoot=sum(0<r['C']<r['D'] for r in rows),zero=sum(r['D']==0 for r in rows),scale_floor=sum(r['scale']<=1e-12 for r in rows),parents_negative=sum(sum(r['C']/r['scale'] for r in g)<0 for g in pages))
 for ref in ['RV','RAV','L32','Lbf']:
  diff=lambda r,met:r[met]['SS']-r[met]['SF']
  diag['sensitivity_'+ref]=dict(site_flips=sum(diff(r,'L')*diff(r,ref)<0 for r in rows),nonzero=sum(diff(r,'L')!=0 for r in rows),page_flips=sum(x*y<0 for x,y in zip(compare(pages,'S'),compare(pages,'S',ref))))
 diag['energy']={}
 for j,group in enumerate(pages):
  pp=s.read(t/'public/fitA'/tag/f'params_{j}.json')['params']
  for r in group:r['t']['layer']=pp[r['layer']]['b']
 for k in ['K','S','P1','P2','P3','M','F']:
  terms=[(r['t']['e'+k]-r['t']['layer']) for r in rows]
  gain=fmean(d*(r['C']-2*r['D']*r['t']['layer'])/r['scale']for d,r in zip(terms,rows))
  cost=fmean(d*d*r['D']/r['scale'] for d,r in zip(terms,rows))
  diag['energy'][k]=dict(linear=gain,quadratic=cost,net=gain-cost)
  check(abs(gain-cost-fmean(r['L']['layer']-r['L']['e'+k]for r in rows))<1e-10,'energy identity')
 return table,means,contrast,detail,dict(extra=extra,diagnostics=diag,fixed=fixed,key=gate)
def generate(temp):
 s.Z=temp
 unpack(temp)
 root=temp/'resultsA'
 screen={'schema':'r14-cal-v1','models':{}}
 allrows=[[],[],[],[]];res={}
 for tag in 'BQ':
  sites=s.load(tag,temp/'public/evalA')
  audit=s.audit(tag,'fitA',sites)
  screen['models'][tag],q=s.summarize(tag,sites)
  q.update(audit);same(q,s.read(root/'audit.json')[tag])
  out=data(temp,tag,sites,q)
  for a,b in zip(allrows,out[:4]):a.extend(b)
  res[tag]=out[4]
 same(screen,s.read(root/'cal_screen.json'))
 g=gates.screen(screen)
 same(g,s.read(root/'cal_gate.json'))
 second=independent14.check(screen,g);same(second,s.read(root/'independent.json'))
 outputs=temp/'tables';outputs.mkdir()
 for name,body in zip(['cal_oof.csv','arm_means.csv','effects.csv','attribution.csv'],allrows):
  csvsave(outputs/name,body)
 (outputs/'diagnostics.json').write_text(json.dumps(res,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf-8')
 for f in ('cal_gate.json','cal_screen.json','audit.json','independent.json'):
  shutil.copyfile(root/f,outputs/f)
 return outputs,g,res
def main(write=False):
 with tempfile.TemporaryDirectory() as td:
  folder,g,r=generate(Path(td).resolve())
  if write:
   (D/'tables').mkdir(exist_ok=True)
  from detail14 import write as make_detail
  make_detail(folder)
  for p in folder.iterdir():
   q=D/'tables'/p.name
   if write:
    if q.exists():check(q.read_bytes()==p.read_bytes(),'do not replace prior '+q.name)
    else:shutil.copyfile(p,q)
   elif q.suffix=='.json':same(s.read(p),s.read(q))
   else:
    with open(p,encoding='utf-8') as a,open(q,encoding='utf-8')as b:
     aa=list(csv.DictReader(a));bb=list(csv.DictReader(b))
     check(len(aa)==len(bb),q.name)
     for x,y in zip(aa,bb):
      check(x.keys()==y.keys(),'columns')
      for k in x:
       if x[k]!=y[k]:same(float(x[k]),float(y[k]),q.name+'/'+k)
 print('PASS: anonymous site matrices -> document losses -> both decision implementations',g['status'],g.get('selected'))
 if (D/'verdict.json').exists():
  verdict=s.read(D/'verdict.json')
  if g['status']=='NO_ROUTE':
   check(verdict['decision']=='STOP_CURRENT' and not verdict['P3_executed'] and not g['need_word'],'verdict')
   for tag in 'BQ':
    check(not any(v['pass']for v in g['models'][tag]['routes'].values()),tag)
  for tag in 'BQ':
   for k,v in verdict['local'][tag].items():
    same(v,fmean(s.read(D/'tables/cal_screen.json')['models'][tag]['L'][k]))
  print('PASS verdict',verdict['decision'])
 if (D/'tables/retarget_audit.json').exists():
  import attest14
  same(attest14.validate(),s.read(D/'tables/retarget_audit.json'))
  print('PASS second CPU target audit')
 if (D/'p1/public_files.json').exists():
  for f,h in s.read(D/'p1/public_files.json')['sha256'].items():
   check(s.digest(D/'p1'/f)==h,'P1 '+f)
  for name in ['rebuild.py','check.py']:
   subprocess.run([sys.executable,'-B',name],cwd=D/'p1',check=True)
 if (D/'SHA256SUMS').exists():
  n=0
  for line in (D/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
   h,f=line.split('  ',1);check(s.digest(D/f)==h,f);n+=1
  print('PASS manifest',n)
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--materialize',action='store_true')
 main(parser.parse_args().materialize)
