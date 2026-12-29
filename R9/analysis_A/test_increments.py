"""Synthetic CPU checks. python -B analysis_A/test_increments.py from R9."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from a9test import *
import a9inc as inc
import a9locks
torch.set_num_threads(1)
torch.manual_seed(6122)
p,e=synthetic()
for typ in ['N','X','W','A1','A3','low']:
 if len(typ)==1:
  plan=a9locks.Lock(p,core9.TABLES[typ],'lock')
 elif typ=='A1':
  plan=ap.Paths(p,'qu33')
 elif typ=='low':
  plan=ap.make_plan('A2low',p,'0',core9,None)
 else:
  plan=ap.Synthetic(p,core9.TABLES['N'])
 out=inc.evaluate(plan,e,True,False,True)
 check_replay(out)
 print(typ,len(plan.rows),out['first']['trace']['noop_max'])

for typ in 'NXW':
 plan=a9locks.Lock(p,core9.TABLES[typ],'remove')
 out=inc.evaluate(plan,e,False,False,True)
 check_replay(out)
 for t in ('first','fixed'):
  tab=out[t]['tables']
  assert tab['raw']==tab['natural']==tab['zero']
 print('zero',typ)
from a9test import *
import a9inc_more as ext, a9inc as inc
torch.set_num_threads(1);torch.manual_seed(1)
p,e=synthetic()
p.model.tag='B'
for key in 'NCD':
 plan=ext.Bridge(p,core9.TABLES[key],key)
 out=inc.evaluate(plan,e,False,False,True)
 print(key,len(plan.rows),out['first']['trace']['local']['early']['gap'],out['first']['trace']['local']['early_with_9']['gap'])
for key,L,S,P in [('E',42,23,6),('N',30,19,5)]:
 p,e=synthetic();p.model.tag=key
 p.full.extend([tuple(torch.randn_like(z)for z in p.full[0])for _ in range(S+1-15)])
 p.model.rule.update(owner=[i if i<=S else S if (i+1)%P==0 else S-1 for i in range(L)],sources={"global":list(range(P-1,S+1,P))},n=L,tag=key,price=[64]*(S+1))
 p.model.L=L
 p.model.mods=[object()for _ in range(L)]
 p.model.layers={id(z):i for i,z in enumerate(p.model.mods)}
 for k,b in [('qu33',3),('qcredit',6)]:
  p.meta['config'][k]=[[p.N,b,b]for _ in range(S+1)]
  a=ap.Paths(p,k)
  out=inc.evaluate(a,e,True,False,True)
  check_replay(out)
  print(k,key,a.target,a.early,len(a.rows),out['fixed']['trace']['noop_max'])

