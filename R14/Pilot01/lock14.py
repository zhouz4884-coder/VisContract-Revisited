from pathlib import Path
from hashlib import sha256
import json, sys, time, os
Z=Path(__file__).resolve().parent
R=Z.parents[1]
def digest(f):return sha256(f.read_bytes()).hexdigest()
def put(f,v):
 f=Z/f
 assert f.resolve()==f and f.is_relative_to(Z)
 f.parent.mkdir(parents=True,exist_ok=True)
 t=f.with_name(f.name+'.part.'+str(os.getpid()))
 with t.open('x',encoding='utf-8') as out:
  json.dump(v,out,ensure_ascii=False,allow_nan=False,indent=1,default=lambda v:v.item())
 os.link(t,f);t.unlink()
def design():
 import guard12 as g
 assert g.hfile(g.R/'allow10.json')==g.W_HASH and g.W_HASH=='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
 rows=g.W['cal']+g.W['dev']
 assert len(g.W['cal'])==12 and len(g.W['dev'])==48
 for k in ('parent','src'):assert len({w[k] for w in rows})==60
 assert len({w['qid'].split(':')[-1]for w in g.W['cal']}|{i.split(':')[-1]for w in g.W['dev']for i in w['qids']})==108
 assert [w['group'] for w in g.W['dev']]==['DEV2']*24+['DEV1']*24
 for bad in (lambda:g.indexed(48,'B','DEV'),lambda:g.indexed(12,'Q','CAL'),lambda:g.indexed(-1,'B','DEV'),lambda:g.indexed(0,'B','reserve'),lambda:g.direct(g.D/'..'/'not_a_real_object')):
  try:bad()
  except PermissionError:pass
  else:raise AssertionError
 for tag in 'BQ':
  for j in range(12):g.calmeta(tag,j)
  for j in range(48):g.devmeta(tag,j)
 old={n:digest(R/n) for n in ['R10/allow10.json','R12/F01/guard12.py','R12/F01/metric12.py','R12/F01/execution.lock.json','R12/F01/pack12.py','R12/F01/routing12c.py','R13/F01/main.receipt.json','R13/F01/protocol.lock.json','R13/F01/base13b.py','R13/F01/runner13.sh','R13/F01/hookmain.py']}
 assert old['R13/F01/main.receipt.json']=='25bc14f9ed6b2c9ee9a12f3fd5f48c552c60de543095ad97a62156f9d5047b9c'
 env={}
 for tag in 'BQ':
  obj=json.loads((R/'R13/F01/pre2'/tag/'env.json').read_bytes())
  env[tag]={k:obj.get(k) for k in ('tag','torch','transformers','cuda','prior_env')}
 files={k:digest(Z/k) for k in ['Goal.md','p1/p1.lock.json','R14_Gates.py','R14_Pilot_Reference.py','runner14.sh','lock14.py']}
 put('design.lock.json',dict(stage='R14 Pilot01',version=1,at=g.utc(),algorithms=files,upstream=old,history_env=env,protocol='Goal.md sections 0-9 replace local pilot design. Public delivery only by explicit user instruction. No change to frozen upstream.',models={'B':0,'Q':1},precision='native BF16 plus FP64; FP32 sensitivity',devices='dual RTX 3090 cross-run CAL 0,1',fit='ROT GLOBAL K,V. 12 leave-one-parent-out; existing FIT reused. 21 independent in P3.',access=dict(cal=12,dev=48,authorized_qids=108,independent_access=0,reserve_access=0,fake_rejections=5),p1='masked old licensed records only; no feedback',seeds=dict(P=[1401,1402,1403],synth=1414,bootstrap=6123012),views='K KN S F P M per physical owner see Goal 4.3',routes=['ADDR','COST','BOTH','ENERGY'],trigger='Goal 7.3, max passing models, fixed tie order, single optional ADDR KLword; NO_ROUTE forbids further generation',evaluation='5 references incl static and representative native as defined in Goal; locked implementation before CAL screening; decision Goal section 9',scope='P2 on B and Q CAL only. P3 on DEV48 and 24 synthetic pairs only if triggered.'))
if __name__=='__main__':design()
