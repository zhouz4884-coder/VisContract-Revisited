"""No GPU sampling or quality signals. Sequencing solely via sealed candidate receipts and matched technical controls."""
import sys,os,subprocess as sp,time
from guard12 import *
import queue12
from design12 import DEVICE
from audit12r import cross,validate
from historical_controls12 import compare
exe='execute12c.py'
def wait(names):
 while True:
    hist={r['job']:r['rc']for r in queue12.events()if r['stage']=='end'}
    for n in names:
        if n in hist and hist[n]!=0:raise RuntimeError(('unsuccessful job',n,hist[n]))
    if all(n in hist for n in names):return
    time.sleep(12)
def launch(index,jobs):
    print('dispatch',index,jobs,utc(),flush=True)
    return sp.Popen([sys.executable,'-Bu',str(D/'queue12.py'),str(index),'-',*jobs],cwd=D)
def verify_old(pairs):
    report={}
    for t,p in pairs.items():
        prior=rd(D/'history'/('prior'+t+'.json'))
        report[t]=[compare(prior[j],validate(p['main'],j,'P0',t)[1])for j in (0,24)]
    save(D/'audit/pilot_history.json',report)
    assert all(len(a['mismatch'])==0 for q in report.values()for a in q),'R11 pilot mismatch'
def task(job,t,step,start,end):return ','.join([job,t,exe,step,str(start),str(end)])
def run():
    a=rd(D/'allocation.json');p=a['pilots']
    assert rd(D/'audit/patch04.lock.json')['execution']==hfile(D/'execution.lock.json')
    wait(list(rd(D/'calendar.json').values()))
    import freeze12
    freeze12.execution()
    pilot=[]
    for card,targets in enumerate(['BQEMN','QBMEN']):
        plan=[]
        for t in targets:
            home=DEVICE[t]==card
            job=p[t]['main'if home else'cross']
            plan.append(task(job,t,'P0'if home else'cross',0,2))
        pilot.extend(t.split(',')[0]for t in plan)
    wait(pilot)
    time.sleep(12)
    assert 'NameError' in (D/'Schedule.log').read_text() and not (D/'audit/cross.pass.json').exists()
    for f,h in rd(D/'audit/patch04.lock.json')['files'].items():fileok(D/f,h)
    verify_old(p)
    cross(p)
    runall=[]
    for card,targets in enumerate(['BEN','QM']):
        runall.append(launch(card,[task(a['rest'][t],t,'P0',2,48)for t in targets]))
    assert all(sub.wait()==0 for sub in runall)
    print('P0 generation complete',utc(),flush=True)
if __name__=='__main__':run()
