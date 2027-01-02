from pathlib import Path
import subprocess,sys,time
def pending():
 return not all(Path('formal/anchor_'+t+'.json').exists()for t in 'QEL')
while pending():
    time.sleep(20)
card=1-int(next(l.split()[-1]for l in Path('logs/run_L').read_text().splitlines()if ' card 'in l))
for t in 'QEL':
    if Path('formal/strength_'+t+'.json').exists():continue
    while not Path('out/'+t+'/letter/complete.json').is_file():time.sleep(10)
    for j in range(120):
        if int(subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().strip())>22600:break
        time.sleep(5)
    else:raise RuntimeError('busy')
    subprocess.run(['bash','src/env.sh',str(card),t,'strength'],check=True)
    print('finished',t,flush=True)
