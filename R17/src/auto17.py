"""Bounded queue. Load the text-only control after the first sealed multimodal run."""
from queue17 import *
import subprocess
def note(*a):print(time.strftime('%F %T'),*a,flush=True)
def setupL():
    dev=next((tag for tag in 'QE' if Path('formal/'+tag+'.sealed').exists()),None)
    while not dev:
        time.sleep(15)
        dev=next((tag for tag in 'QE' if Path('formal/'+tag+'.sealed').exists()),None)
    card='QE'.index(dev)
    for attempt in range(150):
        free=int(subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().strip())
        if free>22600:break
        time.sleep(5)
    else:raise RuntimeError('occupied card')
    note('card',card)
    with Path('logs/boot_L').open('xb')as fp:
        p=subprocess.Popen(['bash','src/env.sh',str(card),'L','loader17','a'],stdout=fp,stderr=fp,stdin=subprocess.DEVNULL,start_new_session=True)
        note('pid',p.pid)
    while not Path('runtime/queue_L_a').exists():time.sleep(2)
    send('L',0,'pilot17',styles=['letter','number','offset'],run=True)
    send('L',1,'heads17')
    send('L',2,'test17',cases=[['letter',0],['offset',1],['number',2]],label='L1')
    send('L',3,'check17',stage='power')
    send('L',4,'check17',stage='token',version='b')
    for i in range(5):wait('L',i)
    subprocess.run([sys.executable,'-B','src/lock17.py','extend'],check=True)
    run('L',5)
if __name__=='__main__':setupL()
