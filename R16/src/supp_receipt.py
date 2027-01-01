from pathlib import Path
import json,hashlib
def read(path):return json.loads(path.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
out={}
for t in 'QEL':
 root=Path('out/formal_'+t)
 panel={}
 for d in sorted(root.iterdir()):
    f=d/'variants.jsonl'
    if not f.is_file():continue
    done=list(d.glob('*.complete'))
    assert len(done)==1
    meta=read(done[0])
    n=sum(1 for _ in f.open())
    assert n%4==0
    arm_counts={}
    for e in map(json.loads,f.open()):
        arm_counts[e['arm']]=arm_counts.get(e['arm'],0)+1
    assert all(k==4*meta['count'] for k in arm_counts.values())
    panel[d.name]=dict(record=meta,sha256=sha(f),four_question_records=n,arms=arm_counts)
 out[t]=panel
with Path('formal/extras.json').open('x')as f:json.dump(out,f,indent=2)
print({k:[len(v),sum(x['four_question_records']for x in v.values())] for k,v in out.items()})
