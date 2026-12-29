"""R9 forecast-vs-unlocked-truth projection audit. Local CPU only.

python -B c9projection.py
"""
from pathlib import Path
import json
import hashlib
import math
import numpy as np
ROOT=Path(__file__).resolve().parent if __file__!='<stdin>' else Path('.')
F=ROOT/'results/Forecast'
T=ROOT/'results/Truth'
LABELS=('N','X','W')
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def key(q):return hashlib.sha256(json.dumps(q,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def equal(a,b):
 assert np.allclose(a,b,atol=5e-12,rtol=1.e-9),(a,b)
def dot(a,b):return float(np.dot(a,b))
def sq(a):return dot(a,a)
def norm(a):return math.sqrt(sq(a))
def cosine(a,b):
 s=norm(a)*norm(b)
 return dot(a,b)/s if s else None
def median(values):return float(np.median(list(values)))
def same(x,y):return (x<0)==(y<0)
def correction(a,h):return 2*dot(a,h)+sq(h)
def check_pred(p,det=True):
 a,d,e,h,ha=map(lambda k:np.asarray(p[k]),('a','d','e','h_later','h_all'))
 y=a+d+e
 equal(p['P_u'],correction(a,d));equal(p['P_v'],correction(a,e))
 equal(p['P_cross'],2*dot(d,e))
 equal(p['P_g1'],p['P_u']+p['P_cross'])
 equal(p['F_g1'],p['F_u']+p['F_cross'])
 equal(p['R_later'],correction(y,h));equal(p['R_all'],correction(y,ha))
 equal(p['g1_CG'],p['g0']+p['G'])
 equal(p['g1_CH'],p['g1_CG']+p['R_later']);equal(p['g1_CH_all'],p['g1_CG']+p['R_all'])
 equal(p['P_g1_CH'],p['P_g1']+p['R_later'])
 by=np.asarray(p['by_reader'] if 'by_reader' in p else p['per_reader'])
 assert len(by)==5
 equal(h,by[1:].sum(0));equal(ha,by.sum(0))
 if det:
  assert p['lost_d']>=-1.e-10 and p['lost_e']>=-1.e-10
  # The residual bilinear form is a PSD covariance on the tail.
  tail_cross=p['F_cross']-p['P_cross']
  assert abs(tail_cross)<=2*math.sqrt(max(0,p['lost_d'])*max(0,p['lost_e']))+1.e-10
 return a,d,e,h,ha


def effrank(mass):
 x=np.asarray(mass)
 # Effective rank for the grouped logit metric only, not the network's Jacobian.
 A=np.diag(x)-np.outer(x,x)
 return float(np.trace(A)**2/sq(A.ravel())) if sq(A.ravel()) else 0.

def verify():
 env=read(F/'env.json');tenv=read(T/'env.json')
 lock=read(F/'forecast.lock.json');cal=read(F/'calibration.lock.json')
 split=read(ROOT/'split.json')
 assert digest(F/'forecast.lock.json')==tenv['forecast']=='8f61c01cda0bb2c463218b493395a67b7ca08754dcbedc45fb10c67030fe8361'
 assert cal['utc']<=lock['utc']<=tenv['unlock_time']
 assert len(lock['hashes'])==38 and all(digest(F/path)==s for path,s in lock['hashes'].items())
 assert [digest(F/f'i{i:04d}.json') for i in range(12)]==cal['hashes']
 assert digest(ROOT/'tri9.py')==env['script'] and digest(ROOT/'truth9.py')==tenv['script']
 assert digest(ROOT/'c9math.py')==env['formulas']
 assert digest(ROOT/'split.json')==env['split']==tenv['split']
 assert digest(ROOT/'grids9.py')==env['grids']
 assert env['tables']==tenv['tables']
 eligible={key(layout)for layouts in env['tables'].values()for layout in layouts[:3]}
 held={key(layouts[3]) for layouts in env['tables'].values()}
 assert not eligible&held
 records=[]
 for i in range(36):
  fo=read(F/f'i{i:04d}.json');tr=read(T/f'i{i:04d}.json')
  part='cal' if i<12 else 'dev';u=i if i<12 else i-12
  assert fo['src']==tr['src'] and fo['part']==tr['part']==part
  assert fo['idx']==tr['index']==split[part][u] and fo['N']==tr['N'] and fo['s']==tr['s']
  if part=='dev':
   meta=split['parents'][str(fo['idx'])]
   assert meta['sha']==fo['src'] and meta['ids']==fo['ids']
  else:
   meta=split['calibration']['B'][u]
   assert meta['src']==fo['src'] and [meta['qid']]==fo['ids']
  assert len(fo['turns'])==len(tr['turns'])==(1 if part=='cal' else 2)
  for j,(f,t) in enumerate(zip(fo['turns'],tr['turns'])):
   assert f['history']==t['history'] and set(f['predicted'])==eligible and set(t['logits'])==eligible|held
   assert all(t['logits'][k]==v for k,v in f['predicted'].items())
   basis=f['basis'][0]
   assert basis['k']==7 and f['first']==basis['top'][0]
   equal(sum(basis['mass']),1.)
   for name in LABELS:
    p=f['rows'][name];a=t['rows'][name]
    aa,d,e,h,ha=check_pred(p)
    y=aa+d+e
    rho=np.asarray(a['projected_residual'])
    l0,lu,lv,lvv=a['kl']
    equal([l0,lu,lv,a['plus']],[p['Dc'],p['Du'],p['Dv'],p['Dplus']])
    equal(lu-l0,p['g0']);equal(p['G'],a['G'])
    equal(lvv-a['plus'],a['R']);equal(lvv-lv,a['g1']);equal(a['g1']-a['g0'],a['gamma'])
    equal(p['g1_CG']+a['R'],a['g1'])
    for kind,v in (('later',h),('all',ha)):
     est=a['compare'][kind]
     equal(est['absolute_residual_gain'],abs(a['R'])-abs(a['R']-p['R_'+kind]))
     equal(est['distance'],norm(v-rho));equal(est['residual_norm'],norm(rho))
     bound=2*norm(y+v)*norm(rho-v)+sq(rho-v)
     equal(est['bound'],bound)
     equal(est['square_diff'],abs(correction(y,rho)-correction(y,v)))
     assert est['square_diff']<=bound+1.e-10
    audit=u<4 and j==0
    assert ('audit' in p)==audit
    if audit:
     ex=p['audit']
     assert len(p['random'])==8 and ex['extra_vjp']==28 and ex['extra_forward']==11
     for n in (0,1):
      q=ex['rand'+str(812281700+n*1009+u*2)]
      check_pred(q,False)
      equal([q[k]for k in ('P_u','P_v','P_cross','P_g1')],p['random'][n])
     check_pred(ex['K12'])
     steps=ex['finite_later'];assert [r['step'] for r in steps]==[.25,.5,1.,2.]
     for step in steps:
      g=np.array(step['projected'])
      equal(step['h_norm'],norm(h));equal(step['fd_norm'],norm(g));equal(step['diff'],norm(g-h))
      if step['cosine'] is not None:equal(step['cosine'],cosine(g,h))
    records.append(dict(part=part,label=name,pos=u,turn=j,idx=fo['idx'],src=fo['src'],audit=audit,p=p,a=a,
                        top=basis['mass'][0],tail=basis['tail'],rank=effrank(basis['mass']),rho=rho,h=h,y=y,sqR=correction(y,rho)))
 for part in ('cal','dev'):
  for name in LABELS:
   sel=[q for q in records if q['part']==part and q['label']==name]
   for k in ('g0','G','R_later','R_all','g1_CG','g1_CH','g1_CH_all','F_g1','P_g1'):
    equal(np.mean([q['p'][k] for q in sel]),lock['rules'][part][name][k])
 return records

def fd_stats(items):
 pairs=[(o,s) for o in items for s in o['p']['audit']['finite_later']]
 def summary(pairs):
  cosine_seq=[s['cosine'] for _,s in pairs if s['cosine'] is not None]
  ratios=[s['fd_norm']/s['h_norm'] for _,s in pairs if s['h_norm']>0]
  errors=[s['diff']/s['h_norm'] for _,s in pairs if s['h_norm']>0]
  opp=[o['p']['R_later']*s['kl_at_plus']<0 for o,s in pairs]
  mism=[o['a']['R']*s['kl_at_plus']<0 for o,s in pairs]
  return dict(n=len(pairs),undefined=len(pairs)-len(cosine_seq),negative=sum(v<0 for v in cosine_seq),
      median_cos=median(cosine_seq),median_abs_cos=median(map(abs,cosine_seq)),min_ratio=min(ratios),median_ratio=median(ratios),
      max_ratio=max(ratios),median_relative_error=median(errors),near_half_to_double=sum(.5<=a<=2 for a in ratios),
      positive_and_scaled=sum(s['cosine'] is not None and s['cosine']>0 and .5*s['h_norm']<=s['fd_norm']<=2*s['h_norm'] for _,s in pairs),
      fd_kl_opp=sum(opp),fd_truth_opp=sum(mism),
      forward_asymmetry=median(abs(s['plus_perturb']-s['minus_perturb'])/max(1.e-30,s['plus_perturb']+s['minus_perturb']) for _,s in pairs))
 def changes(x):
  return min(x)<0 and max(x)>0
 s_all=summary(pairs)
 s_all.update(direction_reversals=sum(changes([s['cosine'] or 0. for s in o['p']['audit']['finite_later']])for o in items),
              kl_reversals=sum(changes([s['kl_at_plus'] for s in o['p']['audit']['finite_later']])for o in items),
              step_all_aligned=sum(all(s['cosine'] is not None and s['cosine']>0 for s in o['p']['audit']['finite_later']) for o in items),
              step_all_aligned_scaled=sum(all(s['cosine'] is not None and s['cosine']>0 and .5*s['h_norm']<=s['fd_norm']<=2*s['h_norm'] for s in o['p']['audit']['finite_later']) for o in items))
 return dict(total=s_all,by_step={str(t):summary([(o,s)for o,s in pairs if s['step']==t]) for t in (.25,.5,1.,2.)})


def micro(items):
 assert all(o['audit']for o in items)
 p=[o['p']for o in items];K=[q['audit']['K12']for q in p]
 rand=[[v for k,v in q['audit'].items() if k.startswith('rand')]for q in p]
 assert all(len(r)==2 for r in rand)
 def flip(k,q,q2):
  return sum(not same(a[k],b[k]) for a,b in zip(q,q2))
 def ratio(k,q,q2):
  return np.sum([abs(a[k]-b[k])for a,b in zip(q,q2)])/np.sum([abs(a[k])for a in q])
 out=dict(n=len(items),K7_K12={k:dict(flip=flip(k,p,K),relative_abs=ratio(k,p,K))
                               for k in ('P_u','P_cross','P_g1','R_later','g1_CH')})
 flat=[a for r in rand for a in r]
 orig=[q for q in p for j in range(2)]
 out['true_random_vjp']={k:dict(flip=flip(k,orig,flat),relative_abs=ratio(k,orig,flat))for k in ('R_later','g1_CH')}
 out['random8_vs_full_count']={}
 for j,k in enumerate(('F_u','F_v','F_cross','F_g1')):
  out['random8_vs_full_count'][k]=[sum(not same(q['random'][seed][j],q[k])for q in p) for seed in range(8)]
 out['K7_vs_full_count']={k:sum(not same(q['P'+k[1:]],q[k])for q in p) for k in ('F_u','F_v','F_cross','F_g1')}
 out['fd']=fd_stats(items)
 return out


def total(items):
 p=[o['p'] for o in items];a=[o['a'] for o in items]
 alg=lambda k:np.array([q[k]for q in p])
 target=lambda k:np.array([q[k]for q in a])
 FF,K7,cg,ch=map(alg,('F_g1','P_g1','g1_CG','g1_CH'))
 true,R=target('g1'),target('R')
 h=alg('R_later')
 rho=np.array([o['sqR'] for o in items])
 tail={k:float(alg('lost_'+k).sum()/sum(q['lost_'+k]+sq(q[k]) for q in p))for k in ('d','e')}
 tail['de']=float((alg('lost_d')+alg('lost_e')).sum()/sum(q['lost_d']+q['lost_e']+sq(q['d'])+sq(q['e'])for q in p))
 def compared(x,y):
  return dict(flip=int(((x<0)!=(y<0)).sum()),mae=float(abs(x-y).mean()),mean=float(x.mean()))
 out=dict(n=len(p),mean_tail=np.mean([o['tail']for o in items]),max_tail=max(o['tail'] for o in items),loss_fraction=tail,
          K7_FF=compared(K7,FF),FF_CG=compared(FF,cg),CG_true=compared(cg,true),CH_true=compared(ch,true),
          K7_true=compared(K7,true),FF_true=compared(FF,true),true=true.mean(),
          path_vs_projected=compared(h,rho),projected_vs_real=compared(rho,R),path_vs_real=compared(h,R),
          abs_gain=(abs(R)-abs(R-h)).mean(),corr_gain=int((abs(R)>abs(R-h)).sum()),true_R=R.mean(),
          sign_corrected=int((((cg<0)!=(true<0))&((ch<0)==(true<0))).sum()),
          sign_destroyed=int((((cg<0)==(true<0))&((ch<0)!=(true<0))).sum()),
          cos_h_rho=median([q['compare']['later']['cosine']for q in a]),
          median_h_over_rho=median(norm(o['h'])/norm(o['rho']) for o in items if norm(o['rho'])>0),
          projection_KL_ratio=float(np.mean(abs(FF-K7))/np.mean(abs(FF-cg))))
 return out

def spread(rows):
 unit=[]
 for o in rows:
  records=o['p']['audit']['finite_later']
  full=np.array([s['logit_norm'] for s in records])
  proj=np.array([s['fd_norm'] for s in records])
  d=np.array([s['step'] for s in records])
  assert np.min(full)>0
  stepdiff=2*d*full
  adj=[cosine(x['projected'],y['projected']) for x,y in zip(records,records[1:])]
  unit.append(dict(part=o['part'],index=o['idx'],label=o['label'],top=o['top'],tail=o['tail'],
         full_span=stepdiff.tolist(),full_ratio=stepdiff[-1]/stepdiff[0],
         projected_ratio=8*proj[-1]/proj[0],stats=[s['cosine'] for s in records],
         median_adjacent=median(adj),opposite_adjacent=sum(v<0 for v in adj)))
 arr=np.stack([t['full_span'] for t in unit])
 return dict(n=len(rows),full_span_median=np.median(arr,axis=0).tolist(),
             full_ratio_median=median(x['full_ratio']for x in unit),
             full_ratio_min=min(x['full_ratio'] for x in unit),full_ratio_max=max(x['full_ratio'] for x in unit),
             projected_ratio_median=median(x['projected_ratio']for x in unit),
             adjacent_negative=sum(x['opposite_adjacent'] for x in unit),
             by_case=unit)

def audit_all():
 q=verify()
 assert len(q)==180 and sum(t['audit']for t in q)==24
 out={}
 for part in ('cal','dev'):
  rows=[o for o in q if o['part']==part]
  data=out[part]={}
  for name in LABELS:
   subset=[o for o in rows if o['label']==name]
   v=data[name]=total(subset)
   v['Fisher_vs_K7']={k:sum(not same(x['p'][k],x['p']['P'+k[1:]]) for x in subset)
                        for k in ('F_u','F_v','F_cross','F_g1')}
   v['choice_changes']=[dict(idx=x['idx'],turn=x['turn']+1,CG=x['p']['g1_CG'],CH=x['p']['g1_CH'],
                            true=x['a']['g1']) for x in subset if not same(x['p']['g1_CG'],x['p']['g1_CH'])]
   v['micro']=micro([o for o in subset if o['audit']])
   gain=np.array([o['a']['compare']['later']['absolute_residual_gain'] for o in subset])
   byparent=gain.reshape(-1,1 if part=='cal' else 2).mean(1)
   v['top_two_fraction']=float(np.sort(abs(byparent))[-2:].sum()/np.abs(byparent).sum())
   v['mean_without_two']=float(np.delete(byparent,np.argsort(-abs(byparent))[:2]).mean())
   v['largest_parent']=subset[int(np.argmax(abs(byparent)))*(1 if part=='cal' else 2)]['idx']
  data['fd']=fd_stats([o for o in rows if o['audit']])
 sel=[o for o in q if o['audit']]
 out['micro']=micro(sel)
 out['span']=spread(sel)
 for kind in ('near_rank1','rest'):
  pool=[o for o in sel if (o['rank']<1.1)==(kind=='near_rank1')]
  out[kind]=dict(n=len(pool),positions=[(x['part'],x['idx'],x['rank'])for x in pool if x['label']=='N'],
                 stats=fd_stats(pool)['total']) if pool else None
 return out

if __name__=='__main__':
 print(json.dumps(audit_all(),indent=1,allow_nan=False,default=lambda x:x.tolist()))

