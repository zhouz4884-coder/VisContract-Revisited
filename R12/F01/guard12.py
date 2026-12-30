"""Explicit named R11 archive access. No discovery of samples."""
import json,hashlib,time,sys,os,datetime,re
from pathlib import Path
D=Path(__file__).resolve().parent;A=D.parents[1]/'R11/A01';R=A.parents[1]/'R10'
assert __debug__ and D.name=='F01'
W_HASH='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
R_HASH='a8a8a4182ed1afdfb79cd0bdd4566f87ec81835bb1f6c1bbabfa30686b065649'
F_HASH='4e383b8993bc3e7362b3ae517de8e6a2e6083d9f0cf783bbe27361d5ac0e33ff'
L_HASH='f0b677da2cd2ec20fd19feb5ec3ef8ebc0af30582c0f82857cbde9dd9b182979'
V_HASH='6e130c28168c2e46c8b339a08c2fd648b8475fda2bfade8164491e04010a271f'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def H(b):return hashlib.sha256(b).hexdigest()
def hfile(f):
 with direct(f).open('rb')as a:return hashlib.file_digest(a,'sha256').hexdigest()
def key(o):return H(json.dumps(o,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
def direct(f):
 p=Path(f).absolute()
 if not (p.is_relative_to(D)or p.is_relative_to(A)or p.is_relative_to(R))or '..'in p.parts:raise PermissionError('out of scope')
 if p.resolve(strict=True)!=p:raise PermissionError('redirected')
 return p
def rd(p):return json.loads(direct(p).read_bytes())
def save(p,y):
 p=Path(p).absolute()
 if not p.is_relative_to(D) or p.resolve()!=p:raise PermissionError('write outside F01')
 p.parent.mkdir(exist_ok=True,parents=True)
 assert not p.exists(),p
 b=y if isinstance(y,bytes)else json.dumps(y,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=lambda v:v.item()).encode()
 tmp=p.with_name(p.name+'.part')
 with tmp.open('xb')as f:f.write(b)
 tmp.rename(p)
 return H(b)
def fileok(path,h):
 assert hfile(path)==h,str(path)
 return direct(path)
def old(n):
 if n not in ('B','E','N','M','Q'):raise PermissionError('unknown model')
 return 'Bank'+('B2'if n=='B'else n)
def codeclist(t):return ['rot']+(['rtn']if t in 'BMQ'else[])+(['kivi']if t in 'BQ'else[])
def legal(t,j,cal):
 old(t)
 if type(j)!=int or not 0<=j<(12 if cal else 48):raise PermissionError('out of range')
 return W['cal'if cal else'dev'][j]
def bankpath(t,j,cell,sha):
 legal(t,j,False)
 if cell not in [t+'_rot',t+'_rtn']or not re.fullmatch('[0-9a-f]{64}',sha):raise PermissionError('not bound')
 if sha not in allowed_blobs(t,j,cell):raise PermissionError('unbound blob')
 return direct(A/old(t)/'store'/str(j)/cell/(sha+'.bin'))
def calpath(tag,j):
 legal(tag,j,True)
 return R/('RiskQ/reference' if tag=='Q'else 'Cal'+tag)
def calmeta(t,j):
 folder=calpath(t,j)
 data=rd(A/'cal11.json')[t][j];row=rd(folder/f'i{j:04d}.json')
 assert all(row[k]==data[k]for k in ('T','src','history','tensor','N','s'))
 assert data['src']==W['cal'][j]['src']and 1<=data['T']<=4
 return data
def devmeta(t,j):
 w=legal(t,j,False)
 k=old(t)+f'/i{j:02d}.json'
 item=rd(fileok(A/k,FROZEN[k]))
 assert item['src']==w['src']and item['qids']==w['qids']and item['j']==j and item['idx']==w['i']
 return item
from functools import lru_cache
@lru_cache(None)
def allowed_blobs(t,j,cell):
 return {v['sha']for m in devmeta(t,j)['archive'][cell]['files'].values()for v in m.values()}
def plan0(c):
 if c not in LOCK:raise PermissionError('unknown unit')
 return rd(fileok(A/'layouts'/c/'plan.json',LOCK[c]['plan']))
def indexed(j,tag,phase):
 if phase not in ('CAL','DEV'):raise PermissionError('unsupported phase')
 return legal(tag,j,phase=='CAL')
W=rd(fileok(R/'allow10.json',W_HASH))
FROZEN=rd(fileok(A/'frozen11.json',F_HASH))['files']
LOCK=rd(fileok(A/'layouts.lock.json',L_HASH))['cells']
def pre():
 import subprocess
 fileok(R/'protocol.lock.json',R_HASH);fileok(A/'protocol.r2.lock.json',V_HASH)
 assert len(W['cal'])==12 and len(W['dev'])==48
 assert [r['group']for r in W['dev']]==['DEV2']*24+['DEV1']*24
 for k in ('parent','src'):assert len({w[k]for w in W['cal']+W['dev']})==60
 assert len({w['qid'].split(':')[-1]for w in W['cal']}|{i.split(':')[-1]for w in W['dev']for i in w['qids']})==108
 bad=0
 for fn in [lambda:indexed(-1,'B','DEV'),lambda:indexed(12,'B','CAL'),lambda:indexed(48,'Q','DEV'),lambda:indexed(15,'B','other'),lambda:bankpath('B',0,'../fake','abc'),lambda:bankpath('B',0,'B_rot','f'*64),lambda:direct(D/'..'/'fake')]:
  try:fn()
  except PermissionError:bad+=1
 assert bad==7
 q=rd(D/'audit/questions.json')
 assert len(q)==48
 raw=rd(A/'inputs11.json')
 for f,h in raw['deps'].items():fileok(A/'deps'/f,h)
 src={};models={}
 for name in ['bank11b.py','run11e.py','read11.py','cal11.py','geom11.py','qcenter11b.py','fit11.py','layout11.py','mech11b.py','cal11.json','inputs11.json']:
  src[name]=hfile(fileok(A/name,FROZEN[name]))
 for t in 'BENMQ':
  job=old(t);env=rd(fileok(A/job/'env.json',FROZEN[job+'/env.json']))
  m=env['env'];plans={}
  for co in codeclist(t):
   if co=='kivi':continue
   c=t+'_'+co;p=plan0(c)
   assert all(p[k]==m['prior'][k]for k in ('owner','price'))
   assert p['glob']==m['prior']['sources']['global']
   assert p['readers']==[[i for i,v in enumerate(p['owner'])if v in group]for group in p['groups']]
   assert p['layouts']['12']==[[1,2]]*len(p['price'])
   plans[c]=key(p)
  models[t]=dict(bank_env=key(m),plans=plans,cal=[],dev=[])
  for j in range(12):
   v=calmeta(t,j)
   fileok(calpath(t,j)/f'c{j:02d}.pt',v['tensor'])
   models[t]['cal'].append(v)
  for j in range(48):
   r=devmeta(t,j);w=W['dev'][j]
   assert q[j]['src']==w['src'] and q[j]['i']==w['i']and w['qids']==[x['id']for x in q[j]['questions']]
   models[t]['dev'].append(dict(j=j,archive=FROZEN[job+f'/i{j:02d}.json'],N=r['N'],s=r['s'],questions=key(q[j]),histories=r['hashes']))
  print('checked',t,flush=True)
 info=dict(source=src,models=models,device=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,uuid','--format=csv'],text=True),python=sys.version,
    at=utc(),allow=W_HASH,ref=L_HASH,denied=bad,n_dev=48,n_cal=12,n_independent=0,questions=hfile(D/'audit/questions.json'))
 print('preflight',save(D/'audit/preflight.json',info))
if __name__=='__main__':pre()
