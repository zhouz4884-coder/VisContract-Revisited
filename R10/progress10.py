"""Read-only progress sampling of R10 worker receipts. Never scans historic data."""
from pathlib import Path
from base10 import *
import statistics,re
def progress():
    root=Path('workers.jsonl')
    lines=[json.loads(u)for u in root.read_text().splitlines()if u.strip()]
    live={r['label']:r for r in lines if r['type']=='start'};stop={r['label']:r for r in lines if r['type']=='end'}
    now=time.time()
    out={'A':dict(gpu_s=0,failed_s=0,by_gpu=[0,0]),'B':dict(gpu_s=0,failed_s=0,by_gpu=[0,0])}
    runs=[]
    for label,meta in live.items():
        assert label.isalnum()
        grp='A' if meta['cmd'][0].startswith(('early10','private10','maina10','rerun10','theory10')) else 'B'
        t=stop.get(label)
        dt=t['seconds']if t else now-meta['launch']
        out[grp]['gpu_s']+=dt;out[grp]['by_gpu'][int(meta['gpu'])]+=dt
        if t and t['rc']!=0:out[grp]['failed_s']+=dt
        obs=[]
        fields=[]
        for j in range(48):
            f=Path(label)/f'i{j:04d}.json'
            if f.is_file():obs.append(f.stat().st_mtime)
        avg=(max(obs)-min(obs))/(len(obs)-1)if len(obs)>1 else None
        runs.append(dict(label=label,phase=grp,active=t is None,rc=None if not t else t['rc'],gpu=meta['gpu'],seconds=dt,n=len(obs),interval=avg))
    return dict(utc=now,stages=out,runs=runs)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='monitor':
        root=Path('checkpoints');root.mkdir(exist_ok=True)
        while not Path('checkpoint.complete').is_file():
            try:
                z=progress()
                for phase,h in [('A',6),('B',8)]:
                    f=root/(phase+'.json')
                    if z['stages'][phase]['gpu_s']>=h*3600 and not f.exists():
                        write(f,z);print('checkpoint',phase,flush=True)
            except (json.JSONDecodeError,FileNotFoundError):pass
            time.sleep(45)
        write(root/'final.json',progress());print('completed',flush=True)
    else:
        z=progress()
        print(z['stages'])
        for u in z['runs']:
            if u['active']or u['rc']:print(u)