from pathlib import Path
import subprocess as sp,time,json,sys
def latest():
    return [json.loads(t)for t in Path('workers.jsonl').read_text().splitlines()if t.strip()]
def total():
    a={};used=0.
    for v in latest():
        if v['type']=='start':a[v['label']]=v['launch']
        else:used+=v['seconds'];a.pop(v['label'],None)
    return (used+sum(time.time()-q for q in a.values()))/3600
if __name__=='__main__':
    g,prev,*jobs=sys.argv[1:]
    if prev!='-':
        print('waiting',prev)
        while not any(q['label']==prev and q['type']=='end'for q in latest()):time.sleep(3)
    for job in jobs:
        n,lib,*args=job.split(',')
        assert not Path(n+'.log').exists()and not Path(n).exists()
        for i in range(900):
            v=int(sp.check_output(['nvidia-smi','-i',g,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
            if v>22200:break
            time.sleep(6)
        assert v>22200
        print('start',n,round(total(),4))
        with open(n+'Svc.log','x')as log:
            p=sp.Popen([sys.executable,'-Bu','worker10.py',g,n,lib,*args],stdout=log,stderr=sp.STDOUT,stdin=sp.DEVNULL)
            Path(n+'Svc.pid').write_text(str(p.pid));rc=p.wait()
        print('end',n,rc,round(total(),4))
        if rc!=0:raise SystemExit(rc)
    print('finished')