"""Exclusive one-GPU queue. No wall-time termination; condition checkpoints in ledger."""
import os,sys,subprocess as sp,hashlib,json,time,re
from pathlib import Path
from datetime import datetime,timezone
def utc():return datetime.now(timezone.utc).isoformat()
def hashfile(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def add(z):
    with Path('workers11.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps(z,ensure_ascii=False)+'\n')
def events():
    return [json.loads(v)for v in Path('workers11.jsonl').read_text(encoding='utf8').splitlines()if v.strip()]if Path('workers11.jsonl').exists()else []
def hours():
    z={};t=0
    for l in events():
        if l['op']=='start':z[l['job']]=l['at']
        else:t+=l['elapsed'];z.pop(l['job'])
    return (t+sum(time.time()-x for x in z.values()))/3600
def worker(i,task):
    job,lib,*args=task.split(',')
    assert re.fullmatch(r'[A-Za-z0-9_]+',job) and not Path(job).exists() and not Path(job+'.log').exists()
    assert lib in ['tf_new','timm_lib']
    dev=sp.check_output(['nvidia-smi','-i',i,'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    assert int(dev[1])>22200,dev
    assert not any(x['job']==job for x in events())
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=i,PYTHONPATH=os.pathsep.join(str(Path(a).resolve())for a in ('.','deps',lib,'kit')))
    cs={str(p):hashfile(p) for g in ('.','deps','kit')for p in Path(g).glob('*.py')if p.resolve()==p.absolute()and p.is_file()}
    assert args[0]in cs
    st=time.monotonic()
    add(dict(op='start',job=job,card=int(i),at=time.time(),utc=utc(),device=dev,cmd=args,lib=lib,code=cs))
    with Path(job+'.log').open('x')as out:
        p=sp.Popen([sys.executable,'-Bu',*args],env=env,stdin=sp.DEVNULL,stdout=out,stderr=sp.STDOUT)
        Path(job+'.pid').write_text(str(p.pid));print('start',job,p.pid,round(hours(),4),flush=True);rc=p.wait()
    add(dict(op='end',job=job,card=int(i),rc=rc,at=time.time(),utc=utc(),elapsed=time.monotonic()-st))
    print('end',job,rc,round(hours(),4),flush=True)
    return rc
if __name__=='__main__':
    i,after,*tasks=sys.argv[1:]
    assert i in ['0','1']
    if after!='-':
        print('waiting',after,flush=True)
        while True:
            finished={x['job']:x['rc']for x in events()if x['op']=='end'}
            if all(t in finished for t in after.split('+')):
                assert not any(finished[t]for t in after.split('+'))
                break
            time.sleep(5)
    for t in tasks:
        while int(sp.check_output(['nvidia-smi','-i',i,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<=22200:time.sleep(15)
        rc=worker(i,t)
        if rc:raise SystemExit(rc)
    print('completed',flush=True)