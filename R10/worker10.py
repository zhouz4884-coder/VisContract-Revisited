"""One measured, exclusive worker for each device. Append-only start and end records."""
from pathlib import Path
import os,subprocess as sp,time,sys,json,hashlib
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
def put(s):
    with Path('workers.jsonl').open('a')as f:f.write(json.dumps(s,ensure_ascii=False)+'\n')
def run():
    g,label,lib,*cmd=sys.argv[1:]
    dev=sp.check_output(['nvidia-smi','-i',g,'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    assert int(dev[1])>=22200,dev
    args=[sys.executable,'-Bu',*cmd]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=g,PYTHONPATH=str(Path('.').resolve())+os.pathsep+str(Path(lib).resolve()))
    stamp=dict(label=label,gpu=g,uuid=dev[0],utc=now(),launch=time.time(),cmd=cmd,library=lib,
       code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in Path('.').glob('*.py')})
    put(dict(type='start',**stamp))
    t=time.monotonic()
    with Path(label+'.log').open('x')as f:
        a=sp.Popen(args,stdout=f,stderr=sp.STDOUT,stdin=sp.DEVNULL,env=env)
        Path(label+'.worker').write_text(str(a.pid))
        print(label,a.pid,flush=True);ret=a.wait()
    dt=time.monotonic()-t;end=dict(type='end',label=label,utc=now(),gpu=g,rc=ret,seconds=dt)
    put(end);print(end,flush=True)
    raise SystemExit(ret)
if __name__=='__main__':run()