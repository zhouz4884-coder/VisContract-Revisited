"""Serial bank continuation with the validated adapter per model."""
from pathlib import Path
import os,sys,subprocess,time
parent,gpu,key=sys.argv[1:4]
pid=int(Path(parent+'.pid').read_text())
print('waiting',parent,pid,flush=True)
while (p:=Path('/proc')/str(pid)/'stat').exists()and p.read_text().split(') ')[-1][0] not in ('Z','X'):time.sleep(5)
assert Path('Price'+key+'/env.json').exists()
assert not Path('Bank'+key+'.log').exists()
with open('Bank'+key+'.log','x')as o:
    p=subprocess.Popen([sys.executable,'-Bu','bank_pair.py',gpu,key,'target_store.py'if key in 'NM'else 'store.py'],stdout=o,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    Path('Bank'+key+'.pid').write_text(str(p.pid))
    assert p.wait()==0
print('finished',key)