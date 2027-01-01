"""Data-only summarization after all outcome seals. No raw generations, logits or identities exported."""
from pathlib import Path
import numpy as np
import sys,json,hashlib,time,os,csv,math,zipfile
from freeze16 import ROOT,STRONG,DEEP,CORE,sha,write,rd
def lines(p):
    return [json.loads(l)for l in p.read_text().splitlines() if l]
def dump(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x',encoding='utf8',newline='\n')as f:json.dump(x,f,allow_nan=False,separators=(',',':'))
def span(rows):
    return {k:int(sum(x['diag'][0]['time'].get(k,0)*1e3 for x in rows)) for k in rows[0]['diag'][0]['time']}
def scan(tag,p,run):
    comp=rd(p/'core.complete')
    lock=rd(p/'before.json')
    times=[rd(x)['done'] for x in (p/'main').glob('*.json')]
    assert len(times)==len(lock['source'])
    reps=list((p/'replay').glob('*.json'))
    assert len(reps)==len(times)
    for f in reps:assert rd(f)['source']==sha(p/'main'/f.name)
    n_pred=sum(1 for l in (p/'predictions.lock.jsonl').open())
    n_obs=sum(1 for l in (p/'observations.jsonl').open())
    counter=dict(observations=n_obs,predictions=n_pred,parents=len(times)//2,first_outcome=min(times),
        last_outcome=max(times),locked=lock['locked'],before_outcome=lock['locked']<min(times),
        hashes={name:sha(p/name)for name in ('observations.jsonl','predictions.lock.jsonl','diagnostics.jsonl','before.json')},
        replay=rd(p/'repeat.complete'),peak=comp['peak'])
    assert counter['before_outcome']
    return counter
def parent_table(folder,keys):
    with np.load(folder/'tables.npz',allow_pickle=False)as z:
        labels=z['strata'].tolist()
        columns={k:z['parent_'+k].tolist()for k in keys}
        assert all(len(v)==len(labels)for v in columns.values())
        return dict(strata=labels,columns=columns)
def extract(tag,version,dst):
    r=Path('out/formal_'+tag)
    score=r/version
    assert (score/'scored.json').is_file()
    root=dst/tag
    profiles={}
    for pair in ['dev_text','xfer_text','xfer_reword']+(['xfer_image']if tag!='L'else []):
        f=score/pair
        x=rd(f/'primary.json')
        y=rd(f/'prediction.json')
        tech=scan(tag,r/pair,version)
        profiles[pair]=tech
        data=parent_table(f/'private_statistics',x['estimates'])
        pred=rd(f/'private_statistics/prediction_parents.json')
        pred={n:pred[n]for n in ['strata','columns']}
        # Only grouped contrasts, no table labels or decoded evidence.
        dump(root/pair/'contrasts.json',dict(task=data,prediction=pred))
        for f1 in ('primary','secondary','prediction','diag_summary','reference'):
            d=rd(f/(f1+'.json'))
            dump(root/pair/(f1+'.json'),d)
        if (f/'private_statistics/deep.npz').is_file():
            with np.load(f/'private_statistics/deep.npz',allow_pickle=False) as deep:
                dump(root/pair/'deep_contrasts.json',dict(strata=deep['strata'].tolist(),
                    columns={k[7:]:deep[k].tolist()for k in deep.files if k.startswith('parent_')}))
    for split in ('dev','xfer'):
        d=rd(score/(split+'_extra')/'extra.json')
        dump(root/(split+'_extra.json'),d)
    modes={k:rd(kx)for k,kx in [(s.name,s/'extra.complete')for s in r.iterdir() if s.is_dir()] if kx.is_file()}
    queue=Path(f'runtime/queue_{tag}_a')
    receipts={f.stem:rd(f)for f in queue.glob('*.done')}
    measure=dict(sources=profiles,extra=modes,receipts=receipts,sealed=rd(Path('formal')/(tag+'.sealed')))
    dump(root/'receipt.json',measure)
def bundle(version,dest):
    os.chdir(ROOT);dst=Path(dest)
    for tag in 'QEL':assert (Path('formal')/(tag+'.sealed')).exists()
    for t in 'QEL':extract(t,version,dst)
    with zipfile.ZipFile(str(dst)+'.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=7)as z:
        for f in sorted(dst.rglob('*.json')):z.write(f,f.relative_to(dst).as_posix())
    print(sha(str(dst)+'.zip'),flush=True)
if __name__=='__main__':bundle(sys.argv[1],sys.argv[2])
