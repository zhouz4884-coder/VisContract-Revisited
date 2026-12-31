"""Rebuild diagnostic finite differences in the final global writer. No data access."""
from pathlib import Path
import json,hashlib,sys,math
from statistics import fmean,median
D=Path(__file__).resolve().parent
Z=D/'public/slope2'
def read(p):return json.loads(p.read_bytes())
def agg(x):
 x=list(x)
 assert x and all(math.isfinite(v) for v in x)
 return dict(n=len(x),mean=fmean(x),median=median(x),maximum=max(x),minimum=min(x))
def stats():
 cal=read(Z/'cal.json')
 assert cal['code']==hashlib.sha256((D/'eval15.py').read_bytes()).hexdigest()
 vals=[]
 for j in range(48):
  row=read(Z/f'{j:02d}.json')
  assert row['code']==cal['code'] and row['j']==j and row['layer']==23
  v=row['results']
  assert v['anchor']['logits_absmax']==0 and v['anchor']['norm_in']==0 and v['anchor']['norm_out']==0
  assert abs(v['cal_opt']['beta']-cal['beta'])<1e-12
  assert v['site']['kl']<=v['anchor']['kl']+1e-9
  if cal['equal'] is not None:assert abs(v['equal']['beta']-cal['equal'])<1e-12
  vals.append(v)
 interior=[v for v in vals if 'plus25'in v]
 d=dict(n=len(vals),interior=len(interior),cal_beta=cal['beta'],cal_right=cal['equal'],scope='E, GL state, old 48 pages, first word, layer 23 only; no new task claims')
 d.update(reordered=sum(read(Z/f'{j:02d}.json')['topk_tie_reordered'] for j in range(48)),max_eps_zero_effect=max(read(Z/f'{j:02d}.json')['eps0_error'] for j in range(48)))
 checks={}
 for name in ['site','cal_opt','radial']+(['equal']if cal['equal'] is not None else []):
  checks[name]=dict(delta_posKL=agg(v[name]['kl']-v['anchor']['kl'] for v in vals),
   abs_margin_change=agg(abs(v[name]['margin']-v['anchor']['margin']) for v in vals),
   top_changed=sum(not v[name]['base_top']for v in vals),third=sum(v[name]['top2_other'] for v in vals),
   max_logit_shift=agg(v[name]['logits_absmax']for v in vals),in_change=agg(v[name]['norm_in']for v in vals),out_change=agg(v[name]['norm_out']for v in vals))
 d['checks']=checks
 if not interior:return d
 assert max(abs(v['site']['derivative'])for v in interior)<1e-9
 finite={}
 for size in ('25','50'):
  res=[]
  for v in interior:
   a,b,c=v['minus'+size],v['site'],v['plus'+size]
   h=float(size)*.001
   assert abs(b['beta']-a['beta']-h)<1e-10 and abs(c['beta']-b['beta']-h)<1e-10
   excess=.5*(a['kl']+c['kl'])-b['kl']
   assert excess>=-1e-9
   res.append(dict(KL_excess=excess,KL_quadratic=.5*b['curvature']*h*h,
      margin_derivative=(c['margin']-a['margin'])/(2*h),abs_difference=abs(c['margin']-a['margin']),
      pair_flip=int(c['margin']*a['margin']<0),tied=int(a['margin']==0 or c['margin']==0),
      flipGLtop=int(a['base_top']!=c['base_top']),third=int(a['top2_other']or c['top2_other'])))
  finite[size]=dict(KL_excess=agg(x['KL_excess']for x in res),quadratic=agg(x['KL_quadratic']for x in res),
      paired_abs_margin=agg(x['abs_difference']for x in res),
      pair_flip=sum(x['pair_flip']for x in res),tied=sum(x['tied']for x in res),flipGLtop=sum(x['flipGLtop']for x in res),third=sum(x['third']for x in res),
      changed=sum(x['abs_difference']>0 for x in res))
 d['finite']=finite
 d['KL_50_to_25']=finite['50']['KL_excess']['mean']/finite['25']['KL_excess']['mean']
 den=finite['25']['paired_abs_margin']['mean']
 d['margin_50_to_25']=finite['50']['paired_abs_margin']['mean']/den if den else None
 d['nonzero_same_sign']=sum((v['plus25']['margin']-v['minus25']['margin'])*(v['plus50']['margin']-v['minus50']['margin'])>0 for v in interior)
 return d
if __name__=='__main__':
 data=stats()
 if '--write' in sys.argv:
  with (D/'public/slope.json').open('x',encoding='utf8')as f:json.dump(data,f,allow_nan=False,indent=1)
 else:
  import verify_new15
  verify_new15.same(data,read(D/'public/slope.json'),'slope')
 print('Verified 48 historical E4B probes',data['interior'])
