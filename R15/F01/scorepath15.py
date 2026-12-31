"""Grade old first-answer diagnostic trajectories at the approved offline location."""
import json,hashlib,csv
from pathlib import Path
import gzip
import grade15
P=Path(__file__).resolve().parent
def run():
 seen={};p0=P.parents[1]/'R12'/'F01'/'R12_F01_share'/'results'/'p0'/'anonymous.csv.gz'
 assert hashlib.sha256(p0.read_bytes()).hexdigest()=='a040eb343cefc3b3db9b84df41887df0f1d32e8c86a93bd83f90ea420cec5620'
 with gzip.open(p0,'rt',encoding='utf8')as src:
  for row in csv.DictReader(src):
   if row['cell']!='E_rot' or row['scope']!='GLOBAL':continue
   if row['panel']=='A' and row['layout']=='BF' and row['decoder']=='BF':arm='BF'
   elif row['panel']=='C1'and row['layout']=='12'and row['impl']=='res'and row['donor'] in ('GL','GG'):arm=row['donor']
   else:continue
   seen[int(row['j']),arm]=float(row['first'])
 assert len(seen)==144
 output=[]
 for j in range(48):
  data=json.loads((P/'public/path1'/f'{j:02d}.json').read_bytes())
  f=P.parent/'_new/generated/path1'/f'{j:02d}.json'
  assert hashlib.sha256(f.read_bytes()).hexdigest()==data['answer_receipt']
  priv=json.loads(f.read_bytes())
  assert set(priv)=={'GL','GG','BF'}|({'GLtoGG','GGtoGL'} if data['fork']is not None else set())
  for arm,raw in priv.items():
   # Only the first turn exists in this replay. Do not score a dummy second turn.
   _,metric,soft,refs=grade15._context()
   score=100*metric(raw['text'],refs[j][0])
   val=100*soft(raw['text'],refs[j][0])
   if arm in ('GL','GG','BF'):assert abs(seen[j,arm]-score)<1e-8,(j,arm)
   output.append(dict(j=j,model='E',arm=arm,first=score,soft1=val,cut=int(not raw['eos'])))
 with (P/'public/path_scores.csv').open('x',encoding='utf8',newline='')as f:
  w=csv.DictWriter(f,list(output[0]),lineterminator='\n');w.writeheader();w.writerows(output)
 print('verified',len(output),len(seen))
if __name__=='__main__':run()
