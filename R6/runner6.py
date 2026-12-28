"""Wait for the specified foreground GPU job only, then launch the independent calibration study."""
from pathlib import Path
import sys,time,subprocess,os,json
prev,gpu,key,mode=sys.argv[1:5]
def alive(pid):
    f=Path('/proc')/str(pid)/'stat'
    return f.exists() and f.read_text().split(') ')[1][0]not in ('X','Z')
pid=int(Path(prev+'.pid').read_text());print('waiting',prev,pid)
while alive(pid):time.sleep(4)
assert Path(prev+'.log').read_text().strip().splitlines()[-1].startswith(('finished','completed'))
name=mode+key
assert not Path(name).exists() and not Path(name+'.log').exists()
free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
assert free>22500
lib='tf_new'if key in 'KBE'else 'timm_lib'
with open(name+'.log','x') as log:
    driver={'Price':'valuation.py','Late':'late.py','Confirm':'confirm.py'}[mode]
    p=subprocess.Popen([sys.executable,'-Bu',driver,name,key],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
           env={**os.environ,'PYTHONPATH':str(Path(lib).resolve()),'CUDA_VISIBLE_DEVICES':gpu})
    print('start',name,p.pid);Path(name+'.pid').write_text(str(p.pid))
    status=p.wait();print('end',name,status);assert status==0
print('finished',name)