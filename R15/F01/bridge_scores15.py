"""Post-selection diagnostics linking fixed first-word geometry and each free first answer.
All subgroup statistics are descriptive. No thresholds or action selections are fit here.
"""
from pathlib import Path
from statistics import fmean,median
from collections import Counter
import json,sys,csv,math
D=Path(__file__).resolve().parent/'public'
def read(f):return json.loads((D/f).read_bytes())
EPS=1e-9
def agg(d,key):
 return fmean(x[key] for x in d) if d else None
def contrast(tag,bg,scores):
 e=tag=='E'
 prefix='' if bg=='actual' else 'unit_'
 a,b=('GL','GG')if e else ('half','full')
 pairs=[]
 for j in range(96):
  raw=read('new'+tag+f'/{j:03d}.json')
  t=raw['geom'][bg]['means']
  pa,pb=raw['arms'][prefix+a],raw['arms'][prefix+b]
  A,B=scores[tag,j,prefix+a],scores[tag,j,prefix+b]
  BF=scores[tag,j,'BF']
  def sub(k):return float(B[k])-float(A[k])
  def gap(k):return t[k][b]-t[k][a]
  row=dict(j=j,model=tag,view=bg,delta_U=sub('U'),delta_first=sub('first'),delta_soft1=sub('soft1'),delta_second=sub('second'),
     delta_kl=sub('KL1'),delta_pos=gap('position'if e else 'KLpos'),delta_joint=gap('joint' if e else 'RV'),
     delta_bern=pb['diagnostic']['bern']-pa['diagnostic']['bern'],
     delta_non_top=pb['diagnostic']['tail']-pa['diagnostic']['tail'],
     equals_BF_a=pa['same1'],equals_BF_b=pb['same1'],
     first_wins=sub('first')>EPS,first_loses=sub('first')< -EPS,
     BF_correct=float(BF['first'])==100,cut=bool(pa['cut1'] or pb['cut1']))
  assert abs(row['delta_kl']-row['delta_bern']-row['delta_non_top'])<1e-7
  if e and bg=='actual':
   row['fork']=raw['fork']
   if raw['fork'] is not None:
    v=raw['split']['arms']
    row['A_sufficient']=v['100']['winner']=='G'
    row['C_sufficient']=v['001']['winner']=='G'
    row['B_sufficient']=v['010']['winner']=='G'
    row['A_drop']=v['011']['winner']!='G'
    row['C_drop']=v['110']['winner']!='G'
    row['B_drop']=v['101']['winner']!='G'
    row['any_tie']=any(z['gap']<EPS for z in v.values())
  pairs.append(row)
 def group(rows):
  return dict(n=len(rows),**{k:agg(rows,k)for k in ['delta_U','delta_first','delta_soft1','delta_kl','delta_pos','delta_joint','delta_bern','delta_non_top']},
    first_win=sum(x['first_wins']for x in rows),first_loss=sum(x['first_loses']for x in rows),
    same_A=sum(x['equals_BF_a'] for x in rows),same_B=sum(x['equals_BF_b']for x in rows),
    pos_worse=sum(x['delta_pos']>EPS for x in rows),joint_worse=sum(x['delta_joint']>EPS for x in rows),
    word_worse=sum(x['delta_kl']>EPS for x in rows),word_better=sum(x['delta_kl']< -EPS for x in rows),
    trifold=sum(min(x['delta_pos'],x['delta_joint'],x['delta_kl'])>EPS and x['first_wins']for x in rows),
    first_up_joint_worse=sum(x['first_wins'] and x['delta_joint']>EPS for x in rows),
    first_up_kl_worse=sum(x['first_wins'] and x['delta_kl']>EPS for x in rows),
    first_cut=sum(x['cut']for x in rows))
 out={'all':group(pairs),'bf_exact':group([x for x in pairs if x['BF_correct']]),'both_ended':group([x for x in pairs if not x['cut']]),
   'first_up':group([x for x in pairs if x['first_wins']]),'first_down':group([x for x in pairs if x['first_loses']]),
   'three_worse_first_up':group([x for x in pairs if x['first_wins'] and min(x['delta_pos'],x['delta_joint'],x['delta_kl'])>EPS])}
 if e and bg=='actual':
  for k,func in [('all',lambda x:True),('untied',lambda x:not x['any_tie']),('gain',lambda x:x['first_wins']),('loss',lambda x:x['first_loses'])]:
   v=[x for x in pairs if x['fork']is not None and func(x)]
   out['fork_'+k]=dict(n=len(v),**{c:dict(alone=sum(x[c+'_sufficient'] for x in v),removed=sum(x[c+'_drop']for x in v),both=sum(x[c+'_sufficient']and x[c+'_drop']for x in v))for c in 'ABC'})
 return out
def generate():
 with (D/'new_scores.csv').open(encoding='utf8',newline='')as f:
  scores={(x['model'],int(x['j']),x['arm']):x for x in csv.DictReader(f)}
 assert len(scores)==1440
 return {tag:{bg:contrast(tag,bg,scores)for bg in ['actual','unit']} for tag in 'EQ'}
if __name__=='__main__':
 x=generate()
 if '--write'in sys.argv:
  with (D/'bridge.json').open('x',encoding='utf-8')as f:json.dump(x,f,allow_nan=False,indent=1)
 else:
  from verify_new15 import same
  same(x,read('bridge.json'))
 print('PASS descriptive alignment, 96 paired reports, two models, two backgrounds')
