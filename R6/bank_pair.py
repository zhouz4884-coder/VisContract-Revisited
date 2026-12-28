"""Run complete writer, then verify using a fresh model with the vision modules removed."""
import os,sys,time,subprocess
from pathlib import Path
gpu,key=sys.argv[1:3];driver=sys.argv[3] if len(sys.argv)>3 else 'store.py'
for op,d in [('build','Store'+key),('read','Replay'+key)]:
    assert not Path(d+'.log').exists()and not Path(d).exists()
    assert int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))>22200
    lib='tf_new'if key in 'KBE'else'timm_lib'
    with open(d+'.log','x')as f:
        p=subprocess.Popen([sys.executable,'-Bu',driver,op,d,key],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONPATH=str(Path(lib).resolve())),
                  stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        Path(d+'.pid').write_text(str(p.pid));print('start',d,p.pid)
        status=p.wait();print('end',d,status);assert status==0
    assert Path(d+'.log').read_text().strip().splitlines()[-1]=='completed 192'
print('finished',key)