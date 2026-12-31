"""Cross-check public artifacts and recover the two frozen choices before interpreting results."""
from pathlib import Path
import json,sys,hashlib,math,csv
from statistics import fmean, median
D=Path(__file__).resolve().parent
P=D/'public'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def confirm(v,msg):
 if not v:raise ValueError(msg)
def numbers(a,b):
 return math.isclose(a,b,abs_tol=1.e-10,rel_tol=1.e-10)
def calibration():
 from qread15_check import check as qcheck
 q=qcheck(P)
 e=read(P/'E_cal.json')
 confirm([v['j'] for v in e['rows']]==list(range(12)),'E calibration coverage')
 for bg in ['actual','unit']:
  for measure,both in e['summary'][bg].items():
   for arm in ['GL','GG']:
    v=[a['data'][bg]['means'][measure.replace('median_','')][arm]for a in e['rows']]
    value=median(v)if measure=='median_KL1'else fmean(v)
    confirm(numbers(value,both[arm]),'E calibration mean')
    if measure=='joint':
     for record,x in zip(e['rows'],v):
      gr={}
      for h in record['data'][bg]['rows']:gr.setdefault(h['o'],[]).append(h['views'][arm]['joint'])
      confirm(len(gr)==4 and numbers(fmean(fmean(y)for y in gr.values()),x),'source weighting')
   pick='GL' if both['GL']<=both['GG']+1.e-9 else 'GG'
   confirm(pick==e['choices'][bg][measure],'E selection')
 confirm(e['choice']==e['choices']['actual']['joint'],'E decision')
 return dict(E=e['choice'],Q=read(P/'Q_cal.json')['choice'])
def run():
 manifest=read(D/'new15_hd_manifest.json')
 confirm(sha(D/'new15_hd.lock.json')==manifest['lock'] and sha(D/'new15_hd.audit.json')==manifest['audit'],'manifest origin')
 confirm(len(set(v['source']for v in manifest['rows']))==96,'one report per source')
 confirm(len(set(v['sha']for v in manifest['rows']))==96,'distinct pages')
 stats=read(P/'new_stats.json')
 raw_hash=hashlib.sha256()
 out={'calibration':calibration(),'technical':{}}
 with (P/'new_scores.csv').open(encoding='utf8',newline='')as o:
  by={(r['model'],int(r['j']),r['arm']):r for r in csv.DictReader(o)}
 confirm(len(by)==1440,'matrix')
 for tag in ('E','Q'):
  lock=D/f'new_{tag}.lock.json';rule=read(lock)
  for k,h in rule['code'].items():
   f=(D/'prior/cal15_v0.py' if tag=='Q' and k=='cal15.py' else D/k)
   confirm(sha(f)==h,'version '+k)
  confirm(sha(P/(tag+'_cal.json'))==rule['calibration'],'calibration')
  confirm(sha(D/'new15_hd_manifest.json')==rule['manifest'],'data source')
  secs=[];sizes=[];peak=[];changes=[];times=[];coverage=0;drift=0.
  for j in range(96):
   f=P/('new'+tag)/('%03d.json'%j)
   raw_hash.update(bytes.fromhex(sha(f)))
   p=read(f)
   confirm(p['lock']==sha(lock) and p['j']==j and p['model']==tag and p['input']==manifest['rows'][j]['sha'],'record')
   confirm(set(p['arms'])==set(rule['arms']),'candidate coverage')
   secs.append(p['sec']);sizes.append(p['archive_bytes']);peak.append(int(p['peak']))
   times.append(p['N'])
   for name,z in p['arms'].items():
    s=by[tag,j,name]
    confirm(numbers(float(s['KL1']),z['KL1'])and int(s['same1'])==int(z['same1']),'first token')
    for u in [1,2]:
     confirm(int(s['cut'+str(u)])==z['cut'+str(u)] and 0<z['steps'][u-1]<=24,'generation limits')
     m=z['verify'][u-1]
     if name=='BF':continue
     if tag=='E':
      confirm(m['calls']==7*z['steps'][u-1],'E read coverage')
     else:
      confirm(m['calls']==z['steps'][u-1] and m['layers']==28,'Q read coverage')
      confirm(m['action']==name.replace('unit_',''),'Q action')
      confirm((m['view']=='unit')==name.startswith('unit_'),'Q background')
      drift=max(drift,m['max_drift'])
      if m['action']!='raw':changes.append(m['changed_heads'])
     coverage+=1
  out['technical'][tag]=dict(pages=len(secs),measured_turns_excluding_BF=coverage,archive_min=min(sizes),archive_max=max(sizes),
          n_range=[min(times),max(times)],joint_elapsed=sum(secs),peak_bytes=max(peak),max_probability_drift=drift,
          interventions_nonidentity=sum(x>0 for x in changes),nonbaseline_Q_checks=len(changes))
 confirm(stats['source']['ordered_public_record_set']==raw_hash.hexdigest(),'record order')
 for tag in ['E','B','Q']:
  for f in (P/f'xi_{tag}.json',P/f'{tag}_cal.json'):
   if f.exists() and 'source'in read(f):
    code='xi15.py' if 'xi_' in f.name else 'qread15.py'
    confirm(sha(D/code)==read(f)['source'],'source '+code)
 out['ordered_public_record_set']=raw_hash.hexdigest()
 return out
if __name__=='__main__':
 out=run()
 if '--write'in sys.argv:
  with (P/'integrity.json').open('x',encoding='utf8')as f:json.dump(out,f,indent=1,allow_nan=False)
 else:
  confirm(out==read(P/'integrity.json'),'technical summaries')
 print('PASS technical locks and full coverage',out['technical'])
