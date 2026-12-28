"""Serial runner for independent interventions, retaining every initial failure log."""
from pathlib import Path
import os,time,subprocess,sys
g,prev=sys.argv[1:3]
if prev!='-':
    pid=int(Path(prev+'.pid').read_text())
    print('waiting',prev,pid)
    while (f:=Path('/proc')/str(pid)/'stat').exists()and f.read_text().split(') ')[-1][0]not in ('Z','X'):time.sleep(4)
for spec in sys.argv[3:]:
    driver,name,key=spec.split(',')
    assert not Path(name).exists()and not Path(name+'.log').exists()
    for _ in range(90):
        a=int(subprocess.check_output(['nvidia-smi','-i',g,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        if a>22200:break
        time.sleep(8)
    assert a>22200
    lib='tf_new'if key in 'KBE'else'timm_lib'
    with open(name+'.log','x')as f:
        p=subprocess.Popen([sys.executable,'-Bu',driver+'.py','read',name],env=dict(os.environ,CUDA_VISIBLE_DEVICES=g,PYTHONPATH=str(Path(lib).resolve())),
             stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        Path(name+'.pid').write_text(str(p.pid));print('start',name,p.pid)
        s=p.wait();print('end',name,s)
print('finished')