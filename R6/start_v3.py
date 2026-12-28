"""Isolated runtime, built-in classes; only start after manifest verification and observed GPU release."""
from pathlib import Path
import time,os,sys,subprocess
p=Path('models/LiquidAI__LFM3-VL-2B/verified.manifest')
a=int(Path('BNum.pid').read_text())
def alive(p):
    x=Path('/proc')/str(p)/'stat'
    return x.exists()and x.read_text().split(') ')[-1][0] not in ('X','Z')
def free():return int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
print('Waiting for checkpoint and the grid control')
while not p.is_file()or alive(a):time.sleep(5)
while True:
    if Path('models/google__gemma-4-E4B-it/verified.manifest').exists()and alive(int(Path('RunE.pid').read_text())):time.sleep(6);continue
    if free()>22400:break
    time.sleep(6)
assert not Path('TestV.log').exists()and not Path('TestV').exists()
with Path('TestV.log').open('x')as f:
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'1','USE_HUB_KERNELS':'0','PYTHONPATH':':'.join(str(Path(q).resolve())for q in ['tf_lfm_extra','tf_lfm_deps','tf_lfm','tf_new'])}
    proc=subprocess.Popen([sys.executable,'-Bu','liquid3.py','TestV'],stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env)
    Path('TestV.pid').write_text(str(proc.pid));print('start',proc.pid)
    status=proc.wait()
    print('end',status)
    assert status==0
print('finished')