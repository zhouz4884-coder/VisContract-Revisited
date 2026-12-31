"""Extract timing and test outcomes only, excluding host paths, identifiers and logs."""
from lock14 import *
import re,datetime
def main():
 rows=[]
 for name in ('p0a','p0b','x0','x1','self0','self1','perm0','decode0','pipe0','pipe1','screen0'):
  lines=(Z/'logs'/name).read_text(errors='replace').splitlines()
  events=[x.split()for x in lines if x.startswith(('BEGIN ','DONE '))]
  for i,x in enumerate(events):
   if x[0]!='BEGIN':continue
   if i+1<len(events) and events[i+1][0]=='DONE':
    y=events[i+1];assert y[2:]==x[2:]
    duration=(datetime.datetime.fromisoformat(y[1])-datetime.datetime.fromisoformat(x[1])).total_seconds()
    rows.append(dict(stage=name,job=' '.join(x[3:]),card=int(x[2]),start=x[1],duration_including_startup=duration))
    assert duration>0
  for j in lines:
   if j.startswith('{"synthetic_only"'):a=json.loads(j)
   if j.startswith('{"addr_profile') and name=='self1':b=json.loads(j)
   if j.startswith('TRAIN_OK '):
    key=j.split()[1]
    for entry in rows:
     if entry['job'].startswith('train14 '+key+' '):entry['within_training_seconds']=float(j.split()[-1])
 assert a['trials']==1000 and b['passed']
 put('public/runtime.json',dict(jobs=rows,synth=a,fit=b,
     capture_fit_evaluation_seconds=sum(v['duration_including_startup']for v in rows if v['stage'] in ('p0a','p0b','x0','x1','pipe0','pipe1')),
     note='Wall seconds per bound worker, including I/O. CPU and overlapping diagnostics not summed as GPU work.'))
if __name__=='__main__':main()
