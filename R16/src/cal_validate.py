"""Technical acceptance on calibration parents only. Never reads DEV/XFER observations."""
from pathlib import Path
import json,hashlib,sys
from collections import Counter
from statistics import mean
from extra16 import target
from r16_score import assemble,evaluate
def lines(p):return [json.loads(x)for x in p.read_text().splitlines()]
def read(p):return json.loads(Path(p).read_bytes())
def run():
 inputs={r['id']:r for r in lines(Path('input/cal_inputs.jsonl'))}
 truth={r['id']:r for r in lines(Path('input/cal_truth.jsonl'))}
 table={}
 for tag in 'QE':
    rec={}
    for v in ['text','askp','askv','image','reword']:
        p=Path('out/'+('cal1' if v in ('askp','askv') else 'cal2')+'_'+tag)/('cal_'+v)
        if v not in ('askp','askv'):
            g,o=assemble(Path('input'),'cal',p/'observations.jsonl')
            assert len(o)==24
            b=read(p/'before.json')
            assert b['pred']==hashlib.sha256((p/'predictions.lock.jsonl').read_bytes()).hexdigest()
            assert len(lines(p/'predictions.lock.jsonl'))==192
            assert max(read(f)['done']for f in (p/'source').glob('*.json'))<=b['locked']<min(read(f)['done']for f in (p/'main').glob('*.json'))
            if v=='text':
                old=p.parent.parent/('cal1_'+tag)/p.name
                for file in ['observations.jsonl','predictions.lock.jsonl']:
                    prev,after=lines(old/file),lines(p/file)
                    assert len(prev)==len(after)
                    for i,j in zip(prev,after):
                        for k in ['scores','answers','tokens','stopped','first_id','outside','pred','physical_N']:
                            assert i.get(k)==j.get(k),(file,k)
        obs=lines(p/('variants.jsonl' if v in ('askp','askv')else 'observations.jsonl'))
        x=[r for r in obs if r['arm']=='N']
        assert len(x)==192
        y=[target(inputs[r['id']],truth[r['id']],v) for r in x]
        correct=sum(y1['candidates'][j]==a.strip() and stop for y1,x1 in zip(y,x)for j,a,stop in zip(y1['y'],x1['answers'],x1['stopped']))
        rec[v]=dict(n=len(x)*4,correct=correct,stops=sum(sum(t['stopped'])for t in x))
        if v not in ('askp','askv'):
            di=lines(p/'diagnostics.jsonl')
            rec[v]['maxima']={k:max(max(row['arms']['N'][k])if type(row['arms']['N'][k])==list else row['arms']['N'][k] for row in di)
                  for k in ['algebra_err','qk_native_err','repacked_gap','qk_identity_err','hlh_err','cross_path_err','native_excess','precast_err','cast_err']}
            assert rec[v]['maxima']['qk_native_err']==0 and rec[v]['maxima']['native_excess']==0
            rec[v]['mean_quartet_seconds']={phase:mean(sum(read(f)['diag'][0]['time'].values()) for f in (p/phase).glob('*.json'))for phase in ['source','main']}
    table[tag]=rec
 return table
if __name__=='__main__':
 print(json.dumps(run(),indent=2))
