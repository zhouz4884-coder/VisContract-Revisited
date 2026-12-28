"""Read-only replay of aggregate evidence and deterministic checks from R7/LCKV. No model required.
Run python -B audit_lckv.py. Optional --public-source rechecks public WikiText against its pinned checksum.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import json,math,re,sys
import numpy as np

root=Path(__file__).resolve().parents[2]
p=root/"LCKV"
read=lambda f:json.loads((p/f).read_bytes())
w=read('WMain.json')
v=read('WProbe.json')
i=read('wiki96.ids.json')
l=read('wiki96.lock.json')
group=np.array(i['article'])
allrows=np.arange(len(group))
A=np.unique(group)
a=lambda mode,tag:np.array([r['results'][mode][tag] for r in w['samples']])
b=lambda mode,tag:np.array([r[mode][tag] for r in v['samples']])
sha=lambda f:sha256((p/f).read_bytes()).hexdigest()
expected=['856a3c10154aee1d54132977a1b22a236409a0efc19edd594dea173edff89f47',
          '0a49eadae900b890adb4380ce91cdbe76f3dae23ce7c54b4204b176a1dfc6d16']
assert [sha(f) for f in ['WMain.json','WProbe.json']]==expected
assert w['env']['inputs']==v['inputs']==l['sample_sha']==sha('wiki96.ids.json')
assert w['env']['script']==v['driver']==sha('natural.py')
assert w['env']['reference']==v['ref']==sha('lckv_ref.py')
assert w['env']['config']==sha('../weights/w10/config.json')
assert v["script"]==sha('probe.py')
assert w['env']['weights']==v['weights']=='6d07eabdbaa1683be0a28d1af9a6495ee3f4201b9d04bd9ab9ac4e831188c9b2'
assert w['env']['dtype']=='torch.float32' and w['env']['seed']==0 and not w['env']['compensate']
assert i["article"]==l['selected_groups'] and len(A)==60 and np.array_equal(A,np.arange(60))
assert len(set(l["row_indices"]))==96 and Counter(Counter(group).values())=={2:36,1:24}
ids=np.array(i["input_ids"])
assert ids.shape==(96,145) and ids.min()>2 and ids.max()<32000
assert len(set(map(tuple,ids[:,:128])))==96 and len(set(map(tuple,ids)))==96
for report in (w,v):
 assert len(report["samples"])==96
 for k,row in enumerate(report['samples']):
  assert (k,int(group[k]))==(row['index'],row['article'])
for size in (16,32):
 occurrences=defaultdict(set)
 for ix,row in enumerate(ids):
  for pos in range(146-size):
   occurrences[tuple(row[pos:pos+size])].add(ix)
 print('shared substrings',size,sum(len(s)>1 for s in occurrences.values()))
def source():
 import requests,pyarrow as pa,pyarrow.parquet as pq
 from tokenizers import Tokenizer
 url='https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet'
 sess=requests.Session()
 sess.trust_env=False
 assert l['data'][0]==url
 r=sess.get(url,timeout=(6,30))
 assert r.status_code==200 and len(r.content)==732610 and sha256(r.content).hexdigest()==l['data'][2]
 assert sha('../weights/w10/tokenizer.json')==l['tokenizer'][2]
 tok=Tokenizer.from_file(str(root/'weights/w10/tokenizer.json'))
 raw=pq.read_table(pa.BufferReader(r.content),columns=['text'])['text'].to_pylist()
 assert len(raw)==4358
 key=lambda *args:sha256('/'.join(map(str,[l['seed'],*args])).encode()).hexdigest()
 groups=defaultdict(list)
 seen=set()
 titles=[]
 for ix,t in enumerate(raw):
  t=t.strip()
  if not t:continue
  if t.startswith('=') and t.endswith('='):
   if re.fullmatch(r'= [^=].* =',t):titles.append(ix)
   continue
  if not titles: continue
  seq=tuple(tok.encode(t,add_special_tokens=False).ids[:145])
  if len(seq)!=145 or min(seq)<3 or max(seq)>=32000 or seq in seen:continue
  seen.add(seq)
  groups[key('article',titles[-1])].append((key('row',ix),ix,seq))
 for g in groups:groups[g].sort()
 order=sorted(groups)
 ranks=[(roundn,key('round',roundn,g),ix,groupid,seq)
        for groupid,g in enumerate(order) for roundn,(_,ix,seq) in enumerate(groups[g])]
 selected=sorted(ranks)[:96]
 assert [x[2] for x in selected]==l['row_indices']
 assert [x[3] for x in selected]==i['article']
 assert np.array_equal([x[4]for x in selected],ids)
 print('source verified',len(titles),len(groups),len(seen),len(selected))
if '--public-source' in sys.argv:source()

# Independent sampling of complete clusters, same paragraph weighting as original.
B=20000
counts=np.random.default_rng(6122811).multinomial(60,[1./60]*60,size=B)
W=counts[:,group].astype(float)
W/=W.sum(1,keepdims=True)
def CI(x):
 return np.quantile(np.einsum('ij,j...->i...',W,x,optimize=False),[.025,.975],axis=0)
def report(x):
 return [round(x.mean(),6),*(CI(x).round(6).tolist()),int((x>0).sum()),int((x<0).sum())]
owners=[0,1,2,3,4,16,17,18,19,20,21]
private=[x for x in owners if x!=16]
assert set(w['env']['sparse_owners'])=={'full','thin','repeat'} | {f'{k}{i}' for k in ['drop','keep']for i in owners}
for j in owners:
 assert w['env']['sparse_owners']['drop'+str(j)]==[j]
 assert w['env']['sparse_owners']['keep'+str(j)]==[u for u in owners if u!=j]
assert all(max(x['duplicate_absmax'].values())==0 for x in w['samples'])
for mode in w['env']['methods']:
 expected=w['summary'][mode]
 names=set(w['env']['sparse_owners'])-{'repeat'}
 assert all(set(x['results'][mode])==names for x in w['samples'])
 values={name:a(mode,name) for name in names}
 for name,z in values.items():
  assert np.isfinite(z).all() and z.shape==(96,4)
  np.testing.assert_allclose(z.mean(0),expected['scores'][name],atol=1e-12)
  assert np.min(z[:,1])>=-1e-6 and np.min(z[:,0])>0
  assert np.allclose(z[:,2:]*16,np.rint(z[:,2:]*16))
 print('full',mode,values['full'].mean(0).round(6))
 for k,sign in [('drop',1),('keep',-1)]:
  focus=values[k+'16']
  for label,others in [('terminal',[21]),('later',private[5:]),('earlier',private[:5]),('all_private',private)]:
   delta=sign*(focus-np.mean([values[k+str(j)] for j in others],axis=0))
   tgt=expected['effects'][k+'16_vs_'+label]
   np.testing.assert_allclose(delta[:,:2].mean(0),tgt['nll_kl'],atol=1e-12)
   np.testing.assert_allclose(CI(delta[:,:2]),tgt['pointwise95'],atol=1e-10,rtol=1e-10)
   assert int((delta[:,0]>0).sum())==tgt['wins_nll']
   if label=='terminal':print('terminal',k,report(delta[:,0]))
  hard=sign*focus[:,0]-np.stack([sign*values[k+str(j)][:,0]for j in private]).max(0)
  print('versus pagewise strongest private competitor',k,report(hard))
 checks=[x[mode][k] for x in w['checks'].values()for k in ('full','drop16','drop21','keep16','keep21')]
 for z in ('compact_vs_masked','masked_vs_batch'):
  print(z,max(y[z]['absmax'] for y in checks),sum(y[z]['agree']for y in checks),sum(y[z]['count']for y in checks))
for mode,mainmode in [('released','native'),('paper','native_strict_suffix')]:
 print('probe',mode)
 for name,comparable in [('full','full'),('group','drop16'),('last','drop21')]:
  diff=abs(a(mainmode,comparable)-b(mode,name))
  print('panel',name,diff.max(0))
  assert not diff[:,2:].any()
 for name in ['full','group']:
  np.testing.assert_array_equal(b(mode,name),b(mode,'dup' if name=='full'else'dup_group'))
 for s in ['','other_','strat_','late_','weight_','near_','near2_']:
  print(s,report((b(mode,s+'group')-b(mode,s+'last'))[:,0]))
 full=b(mode,'full')[:,0]
 group_cost=b(mode,'group')[:,0]-full
 singles=np.stack([b(mode,'single'+str(j))[:,0]-full for j in range(5,17)])
 restored=np.stack([b(mode,'group')[:,0]-b(mode,'restore'+str(j))[:,0] for j in range(5,17)])
 print('all vs sum of singles',group_cost.mean(),singles.sum(0).mean(),report(group_cost-singles.sum(0)))
 print('sum rescue',restored.sum(0).mean(),'single16 minus private18',report(singles[-1]-(a(mainmode,'drop18')-a(mainmode,'full'))[:,0]))
 print('single contributions',singles.mean(1).round(4))
 print('single rescues',restored.mean(1).round(4))
 print('over section equally weighted',np.mean([group_cost[group==j].mean() for j in A]))
print('PASS')

