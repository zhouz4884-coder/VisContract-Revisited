"""Predeclared deterministic fitting and evaluation graph."""
from lock14 import *
from R14_Gates import BASE,DIRECT,REQUIRED,ROUTES,CAND
def seal():
 files='Goal.md design.lock.json runner14.sh lock14.py capture14.py fullcap14.py train14.py fit14.py calc14.py evaluate14.py verify14.py view14.py perms14.py self14.py test_score14.py test_fit14.py R14_Gates.py R14_Pilot_Reference.py independent14.py seal14.py screen14.py'.split()
 prior=json.loads((Z/'design.lock.json').read_bytes())
 assert all(digest(Z/f)==h for f,h in prior['algorithms'].items())
 assert all(digest(R/f)==h for f,h in prior['upstream'].items())
 assert len(json.loads((Z/'private/perms/ready.json').read_bytes()))==24
 menu={}
 for name in ROUTES:
  a=CAND[name]
  menu[name]=dict(arm=a,mandatory=list(REQUIRED[name]),layout12=list(dict.fromkeys([a,*REQUIRED[name],*(['SS','SF','FS','FF'] if name in ('COST','BOTH') else [])])),layout21=list(dict.fromkeys([*BASE,'dK','dKN','dS','dF',a,*(['SS','SF','FS','FF'] if name in ('COST','BOTH') else [])])),layout22=['raw'],frozen_swaps='S,P1,P2,P3,M for claims using trained F')
 put('implementation.lock.json',dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),implementation={f:digest(Z/f) for f in files},folds=[dict(j=j,train=[k for k in range(12) if k!=j]) for j in range(12)],views='Goal §4.3 literal compact JSON, PCG64, 1401:1403, M in training portion only',technical='controlled native 12; fp64 joint after W; CPU NumPy implementation on each test site; FP32, BF16 sensitivity; offline teaching separated. Cross GPU capture 0,1',P2='12 on CAL. 21 trained for P3 only per §7.2-7.3. No scores before locked implementation.',nd='max(1e-7,10*max abs signed pair step error including constituent step abs errors), fallback excluded; all-layer mean',gate='Goal §7.3 exact; arm P uses 3 individual results before averaging; no re-selection on DEV',P3=dict(menu=menu,parents=list(range(48)),models=['B','Q'],synth_pairs=24,bootstrap=50000),P4='Goal §9; user requests public anonymous materials'))
if __name__=='__main__':seal()
