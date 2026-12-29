from work11 import *
import json,sys,os,subprocess
from pathlib import Path
def wait_for(job):
    while True:
        for a in events():
            if a['job']==job and a['op']=='end':
                assert a['rc']==0,a['rc']
                return
        time.sleep(30)
if __name__=='__main__':
    job=sys.argv[1]
    assert re.fullmatch('Bank[BENMQ][0-9]*',job)
    wait_for(job)
    for cell in json.load(open(job+'/i00.json'))['archive']:
        name='Sum'+cell
        print(utc(),name,flush=True)
        assert not Path(name).exists()
        with open(name+'.log','x')as f:
            subprocess.run([sys.executable,'-Bu','gsummary11.py',name,cell,'Geo'+cell,job+'/geometry/'+cell],stdout=f,stderr=subprocess.STDOUT,check=True)
    print('completed',utc(),flush=True)
