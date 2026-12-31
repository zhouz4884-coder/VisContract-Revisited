"""Check read-only reproduction metadata without using private model or sample data."""
import hashlib, json
from pathlib import Path
D=Path(__file__).resolve().parent
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads((D/p).read_bytes())
def check():
 assert __debug__
 p=load('public/env_E.json')
 assert p['layers']==42 and p['readers']==[5,11,17,23,29,35,41]
 assert p['shared']==list(range(24,42))
 assert [p['owner'][i]for i in p['readers']]==[5,11,17,23,23,23,23]
 total=0
 for proc,n in [('E1',3),('E2',4),('Q1',2),('E3',1)]:
  for index in range(n):
   row=load(f'public/run_{proc}_{index}.json')
   err=proc=='E1' and index==2
   assert row['status']==('RuntimeError' if err else 'OK')
   for file,h in row['job']['lock'].items():
    path=D/('prior/cal15_v0.py' if err and file=='cal15.py' else 'prior/eval15_v0.py' if proc=='E2' and index==3 and file=='eval15.py' else file)
    assert path.is_file() and H(path)==h,file
   total+=row['elapsed']
 print('PASS: ten job receipts, including resolved pre-calibration failure; job seconds',round(total,2))
 if (D/'verdict.json').is_file():
  v=load('verdict.json')
  a=load('public/new_stats.json')['primary']['columns']
  for k,row in a.items():
   comp=v['primary'][k]
   assert abs(row['mean']-comp['mean'])<1e-9 and row['simultaneous95']==comp['simultaneous95']
  assert not v['independent_access'] and not v['reserve_access']
  print('PASS primary numbers. Research judgment:', v['decision'])
if __name__=='__main__':check()
