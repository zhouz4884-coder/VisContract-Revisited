"""Offline, calibration-only K/V marginal and exact matching on archived search layouts."""
from pathlib import Path
import itertools,json,math,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent if '__file__' in globals() and __file__!='<stdin>' else Path('.')
res=ROOT/'results'
def get(f):return json.loads(f.read_bytes())
def load(cap):
 d=res/'Fit'/('c'+str(cap)); meta=get(d/'meta.json')
 for file,digest in get(d/'time.json')['artifacts'].items():
  assert hashlib.sha256((d/file).read_bytes()).hexdigest()==digest
 pages=[get(p) for p in sorted(d.glob('page*.json'))]
 assert len(pages)==12
 vals={b:[{tuple(y):[np.array(p['raw'][i][b+'_D'][j],dtype=float) for p in pages]for j,y in enumerate(opts)}
        for i,opts in enumerate(meta['menu'])] for b in ('CF','CC')}
 for b in vals:
  for i,actions in enumerate(vals[b]):
   anchor=tuple(meta['anchor'][i]); base=actions[anchor]
   for j,action in enumerate(actions):
    expected=[np.mean(y)-np.mean(x) for y,x in zip(actions[action],base)]
    assert np.allclose(expected,[p['U'][b][i][j]for p in pages],rtol=1e-11,atol=1e-11)
 return meta,pages,vals
def vector(rows):return np.array([np.mean(z)for z in rows],dtype=float)
def subtract(a,b):return [x-y for x,y in zip(a,b)]
def effects(src,o):
 x,y,z,w=(src[k]for k in ((o,o),(o+1,o),(o,o+1),(o+1,o+1)))
 return dict(K=subtract(x,y),V=subtract(x,z),K2=subtract(z,w),V2=subtract(y,w),pref=subtract(z,y))
def aggregate(v):
 x=vector(v);m=np.mean(x); a=np.abs(x).sum()
 one=np.array([np.delete(x,j).mean() for j in range(12)])
 two=np.array([np.delete(x,j).mean() for j in itertools.combinations(range(12),2)])
 times=np.array([[z[t]/len(z) if len(z)>t else 0. for t in range(4)]for z in v])
 assert np.allclose(times.sum(1),x)
 rest=np.array([np.mean(z[1:]) for z in v])
 flat=[(abs(z),i,j,z) for i,seq in enumerate(times)for j,z in enumerate(seq)]
 _,pi,ti,peak=max(flat)
 return dict(mean=m,n=int((x>0).sum()),med=np.median(x),top=int(np.abs(x).argmax()),
             mass=max(abs(x))/a if a else None,top2=np.argsort(-abs(x))[:2].tolist(),
             frac2=sum(np.sort(abs(x))[-2:])/a if a else None,
             omit1=(one.min(),one.max(),int((one<=0).sum())),
             omit2=(two.min(),two.max(),int((two<=0).sum())),bytime=times.mean(0),
             first=times[:,0].sum()/np.sum(x) if np.sum(x) else None,rest=np.mean(rest),
             peak=(pi,ti,peak/12),minuspeak=m-peak/12)
def paired(cap,s,o=1,post=False):
 d=res/'SearchB'/('c'+str(cap))
 groups={}
 lock=get(d/'final.json');m=get(d/'pool.lock.json')['meta']
 for file in sorted(d.glob('eval*.json')):
  r=get(file)
  if r['phase']=='postlock' and not post:continue
  q=list(map(tuple,r['layout']))
  assert len(q)==15 and len(r['values'])==12
  assert sum(w*sum(z) for w,z in zip(m['width'],q))==cap
  assert abs(np.mean(r['values'])-lock['actual'][r['identity']])<1.e-12
  assert hashlib.sha256(json.dumps(q,separators=(',',':')).encode()).hexdigest()==r['identity']
  t=q.pop(s)
  groups.setdefault(tuple(q),{})[t]=(np.asarray(r['values']),r['phase'],r['index'])
 pairs=[]
 for key,actions in groups.items():
  if (o,o+1)in actions and (o+1,o)in actions:
   k=actions[o+1,o];v=actions[o,o+1]
   pairs.append((v[0]-k[0],k[1],v[1],k[2],v[2],key))
 return pairs

def target_bound(p,i,j,t):
 u=p['top_basis'][t]['mass'][0]
 f=p['raw'][i]['full_fisher'][j]
 D=p['raw'][i]['CC_D'][j][t]
 tol=math.sqrt(2*p['T']*f*(1-u)/u)
 return u*math.exp(-D-tol),min(1.,u*math.exp(-D+tol)),tol

def check_bound():
 # Independent random-logit check, with the exact full Fisher computed before aggregation.
 rng=np.random.default_rng(491)
 for _ in range(150):
  f=rng.normal(size=(4,37))*2
  z=f+rng.normal(size=f.shape)
  def lp(x):
   d=x-x.max(axis=-1,keepdims=True)
   return d-np.log(np.exp(d).sum(axis=-1,keepdims=True))
  a,b=lp(f),lp(z)
  p=np.exp(a)
  delta=a-b
  D=(p*delta).sum(1)
  var=(p*(delta-D[:,None])**2).sum(1)
  bound=np.sqrt(var.sum()*(1-p)/p)
  assert ((np.abs(delta-D[:,None])-bound)<1.e-11).all()


def pair_summary(cap,s,o):
 pairs=paired(cap,s,o)
 if not pairs:return None
 x=np.stack([p[0]for p in pairs])
 avg=x.mean(0)
 drops=list(itertools.combinations(range(len(avg)),2))
 return dict(count=len(x),wins=int((x.mean(1)>0).sum()),mean=float(avg.mean()),
     worst_pair=float(x.mean(1).min()),positive_pages=int((avg>0).sum()),
     worst_delete2=float(min(np.delete(avg,p).mean() for p in drops)),
     worst_pair_delete2=float(min(np.delete(x,p,axis=1).mean(1).min() for p in drops)),
     eval_ids=[[p[3],p[4]] for p in pairs])


def saturation(pages,d):
 top=[np.array([t['mass'][0] for t in p['top_basis']]) for p in pages]
 mask=np.concatenate(top)>=.99
 vals=np.concatenate(d)
 return dict(top99=int(mask.sum()),n=len(mask),near_zero_99=int((abs(vals[mask])<=1.e-3).sum()),
             near_zero_other=int((abs(vals[~mask])<=1.e-3).sum()),large_99=float(max(abs(vals[mask]))),
             small_page=int((abs(vector(d))<=.001).sum()))


def directions(src):
 out={}
 for a,b in src:
  for side in (0,1):
   key=(a+1,b) if side==0 else (a,b+1)
   if key not in src:continue
   delta=vector(subtract(src[a,b],src[key]))
   out[f'{a}{b}->{key[0]}{key[1]}']=dict(mean=float(delta.mean()),better=int((delta>0).sum()))
 return out


def run():
 check_bound()
 info=get(res/'Fit'/'env.json')['stamp']['prior']
 out={}
 refs=None
 for cap in (54,45):
  m,pages,vals=load(cap)
  assert info['sources']['global']==[4,9,14]
  assert info['owner'].count(13)>1 and info['owner'].count(14)>1
  summary=dict(owners=info['owner'],widths=m['width'])
  for mode in ('CF','CC'):
   rec=[]
   for s,src in enumerate(vals[mode]):
    o=min(min(a) for a in src)
    ef=effects(src,o)
    item=dict(base=o,raw={str(k):vector(z).mean()for k,z in src.items()},
              step={k:aggregate(v) for k,v in ef.items()},increments=directions(src))
    if mode=='CC':
     item['search']=pair_summary(cap,s,o)
     item['saturation']=saturation(pages,ef['pref'])
     jf=lambda a:m['menu'][s].index(list(a))
     direct=lambda a:np.array([p['raw'][s]['full_fisher'][jf(a)] for p in pages])
     item['Fisher_preference']=float(np.mean(direct((o,o+1))-direct((o+1,o))))
    rec.append(item)
   summary[mode]=rec
   simple=[s for s in range(13) if s not in (4,9)]
   summary[mode+'_ordinary_local']={k:np.median([rec[i]['step'][k]['mean'] for i in simple])
                                   for k in ('K','V','pref')}
  summary['position_bounds']={i:{str(act):target_bound(pages[i],4,j,0)
                       for j,act in enumerate(m['menu'][4])}for i in (11,9,7,1)}
  donor=[]
  paths=res/'SearchB'/('c'+str(cap))
  for z in paired(cap,4,1):
   D=[float(get(paths/f'eval{j:04d}.json')['loss']) for j in z[3:5]]
   donor.append(dict(ids=[z[3],z[4]],K=D[0],V=D[1],delta=D[1]-D[0]))
  summary['paid_source4']=donor
  if refs is not None:
   old,oldvals=refs
   assert all(tuple(a[k] for k in ('src','xhash','T','length'))==tuple(b[k] for k in ('src','xhash','T','length'))
              for a,b in zip(old,pages))
   for i,src in enumerate(vals['CF']):
    for action,v in src.items():
     if action not in oldvals[i]:continue
     assert all(np.allclose(x,y,rtol=1e-12,atol=1e-12)for x,y in zip(v,oldvals[i][action]))
    if i==14:assert (1,1) not in src
  refs=(pages,vals['CF'])
  out[cap]=summary
 return out


if __name__=='__main__':
 print(json.dumps(run(),ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()))

