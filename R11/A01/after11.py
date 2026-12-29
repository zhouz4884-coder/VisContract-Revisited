from pathlib import Path
import json,time,sys,subprocess as sp
file,device,*tasks=sys.argv[1:]
print('waiting',file,flush=True)
while not Path(file).is_file():time.sleep(5)
f=json.loads(Path(file).read_bytes())
assert len(f['cells'])==8
sys.exit(sp.call([sys.executable,'-Bu','work11.py',device,'-',*tasks]))
