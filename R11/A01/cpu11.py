"""Dependency checks for CPU-only jobs. Writes separate logs, never launches a GPU."""
import sys,subprocess as sp,os,time,json,hashlib
from pathlib import Path
from work11 import events,hashfile,utc
after,job,cmd,*args=sys.argv[1:]
print('waiting',after,flush=True)
while True:
    rows=events()
    done={u['job']:u['rc'] for u in rows if u['op']=='end'}
    if all(k in done for k in after.split('+')):
        assert all(done[k]==0 for k in after.split('+'))
        break
    time.sleep(6)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=os.pathsep.join(str(Path(f).resolve())for f in ('.','deps','kit')))
rec=dict(job=job,cmd=[cmd]+args,after=after,code=hashfile(cmd),utc=utc())
rc=sp.call([sys.executable,'-Bu',cmd,*args],env=env)
rec.update(rc=rc,stop=utc())
with Path(job+'.status.json').open('x')as f:json.dump(rec,f)
sys.exit(rc)