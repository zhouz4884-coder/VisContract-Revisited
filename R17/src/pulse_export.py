"""Score only completed, independently checked transient interventions."""
from pathlib import Path
import json,subprocess,sys,zipfile,time
from tables17 import digest
def load(f):return json.loads(Path(f).read_bytes())
f=Path("formal/pulse.json")
d=Path("private")/sys.argv[1]
assert digest('src/pulse.py')==load(f)['code']
for t in "EQL":
    proof=Path('formal/pulse_'+t+'.json')
    while not proof.is_file():time.sleep(10)
    z=load(proof)
    raw=Path("private/pulse_"+t+"/observations.jsonl")
    assert z["lock"]==digest(f) and z["digest"]==digest(raw)
    assert len(z['repeats'])==6 and z['native_checks']==15552
    print(t,time.strftime('%F %T'),flush=True)
    subprocess.run([sys.executable,'-B','src/pulse_stats.py','formal/deep_truth.jsonl',str(raw),str(d/t/'pulse')],check=True)
with zipfile.ZipFile(str(d)+'.zip','x',zipfile.ZIP_DEFLATED)as pack:
    for p in sorted(d.rglob('*.json')):pack.write(p,p.relative_to(d))
print('sha256',digest(str(d)+'.zip'))
