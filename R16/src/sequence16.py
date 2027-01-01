"""Sequence locked phases. Never continue past a failed receipt, and never grade prior to outcome seals."""
from pathlib import Path
import sys,time,os,subprocess,json
from queue16 import jobs,send,llama
from freeze16 import ROOT,sha,rd,write
from offline import gate
os.chdir(ROOT)
def note(*a):print(time.strftime('%F %T'),*a,flush=True)
def wait(t,n):
    f=Path(f'runtime/queue_{t}_a/{n}.done')
    while not f.is_file():time.sleep(10)
    time.sleep(.3)
    rec=rd(f)
    if rec['status']!='ok':raise RuntimeError((t,n,rec))
    note(t,n,round(rec['sec'],1))
def waitfor(path):
    while not Path(path).exists():time.sleep(4)
def confirm(t,begin=11):
    wait(t,begin)
    jobs(t,begin+1,True)
    wait(t,begin+1)
    f=Path('formal/gate.json')
    if t=='Q':
        write(f,gate('Q'))
    waitfor(f)
    if rd(f)['any_output_change']:
        jobs(t,begin+2,depth=True)
        wait(t,begin+2)
        send(t,begin+3,'end')
    else:send(t,begin+2,'end')
    note(t,'intervention and replay done')
    write(Path('formal')/(t+'.sealed'),dict(time=time.time(),lock=sha('formal/lock_L.json' if t=='L' else 'formal/lock.json')))
def external():
    waitfor('formal/Q.sealed')
    for j in range(150):
        idle=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0]
        if int(idle)>22600:break
        time.sleep(4)
    else:raise RuntimeError('card 0 busy')
    with open('logs/boot_L','xb')as fout:
        p=subprocess.Popen(['bash','src/env.sh','0','L','loader_L','a'],stdin=subprocess.DEVNULL,stdout=fout,stderr=fout,start_new_session=True)
        note('LLAMA PID',p.pid)
    waitfor('runtime/queue_L_a')
    llama()
    for i in range(3):wait('L',i)
    subprocess.run([sys.executable,'-B','src/freezeL16.py'],check=True)
    jobs('L',3)
    confirm('L',3)
if __name__=='__main__':
    target=sys.argv[1]
    if target=='L':external()
    elif target in ['Q','E']:confirm(target)
    else:raise ValueError(target)
