"""Run secondary original-question restoration once the second multimodal worker is released."""
from pathlib import Path
import subprocess,time,json,sys
def stamp(t):return Path('formal/'+t+'.sealed')
while any(not stamp(t).exists()for t in 'QE') or not Path('logs/run_L').exists():time.sleep(15)
def reserved():
    for line in Path('logs/run_L').read_text().splitlines():
        if ' card ' in line:return int(line.split()[-1])
    return None
while reserved()is None:time.sleep(5)
card=1-reserved()
print('assigned',card,time.strftime('%F %T'),flush=True)
for tag in 'EQL':
    if Path('formal/anchor_'+tag+'.json').exists():continue
    for j in range(90):
        free=int(subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().strip())
        if free>22600:break
        time.sleep(10)
    else:raise RuntimeError('busy GPU')
    subprocess.run(['bash','src/env.sh',str(card),tag,'original'],check=True)
    print('finished',tag,time.strftime('%F %T'),flush=True)
