"""Append-only observation of this run's named jobs. Resource thresholds never stop workers."""
from work11 import *
import shutil
def snapshot():
    started={u['job']:u for u in events()if u['op']=='start'}
    ended={u['job']:u for u in events()if u['op']=='end'}
    data={};clock=time.time()
    for job,meta in started.items():
        en=ended.get(job);span=en['elapsed']if en else clock-meta['at']
        folder=Path(job)
        pts=[]
        if folder.exists():
            assert folder.resolve()==Path.cwd()/job
            for j in range(48):
                a=folder/f'i{j:02d}.json'
                if a.exists():pts.append(a.stat().st_mtime)
        data[job]=dict(device=meta['card'],seconds=span,n=len(pts),interval=(max(pts)-min(pts))/(len(pts)-1)if len(pts)>1 else None,
            status=en['rc']if en else 'live')
    device=[sum(v['seconds']for v in data.values()if v['device']==k)/3600 for k in [0,1]]
    gpu=sp.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return dict(utc=utc(),card_h=device,total=sum(device),free=shutil.disk_usage('.').free,gpu=gpu.strip(),jobs=data)
if __name__=='__main__':
    if len(sys.argv)>1:
        a=snapshot();print(a['utc'],a['card_h'],a['total'],a['free'])
        print({k:t for k,t in a['jobs'].items()if t['status']!=0})
    else:
        while not Path('stop_observer').exists():
            try:
                a=snapshot()
                with open('usage11.jsonl','a')as f:f.write(json.dumps(a)+'\n')
                for h in (6,16,32,48):
                    mark=Path('mark'+str(h)+'.json')
                    if a['total']>=h and not mark.exists():
                        with mark.open('x')as f:json.dump(a,f)
                        print(a['utc'],h,a['total'],flush=True)
            except Exception as ex:print(type(ex).__name__,flush=True)
            time.sleep(45)
        print('completed')
