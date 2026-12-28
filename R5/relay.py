"""Serial supervised runner for independent stages. Does not replace any prior output."""
from pathlib import Path
import subprocess,sys,os,time,json,signal
gpu,prev=sys.argv[1:3]
assert gpu in ('0','1')
def free():
    return int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
def alive(pid):
    s=Path('/proc')/str(pid)/'stat'
    return s.exists() and s.read_text().split(') ')[1][0] not in ('Z','X')
if prev!='-':
    pid=int(Path(prev+'.pid').read_text())
    print('waiting',prev,pid)
    while alive(pid):time.sleep(5)
    line=Path(prev+'.log').read_text().strip().splitlines()[-1]
    print('previous_last',line)
    # Only schedule independent jobs. Previous failure is logged and does not block unrelated experiments.
fail=[]
for spec in sys.argv[3:]:
    name,argv=spec.split(':',1);args=argv.split(' ');assert args[0].endswith('.py') and name in args
    assert all(not Path(name+suffix).exists() for suffix in ('','.pid','.log'))
    for t in range(24):
        if free()>=22700:break
        time.sleep(5)
    assert free()>=22700
    with open(name+'.log','x') as log:
        proc=subprocess.Popen([sys.executable,'-Bu']+args,env={**os.environ,'R5_NATIVE_REF':'1','CUDA_VISIBLE_DEVICES':gpu},
                 stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        Path(name+'.pid').write_text(str(proc.pid)+'\n')
        print('start',name,proc.pid,time.time(),flush=True)
        status=proc.wait()
        print('end',name,status,time.time(),flush=True)
        if status!=0:
            fail.append(name)
            continue
    assert Path(name+'.log').read_text().strip().splitlines()[-1].startswith(('completed','finished'))
print('failed',fail)
print('finished',flush=True)