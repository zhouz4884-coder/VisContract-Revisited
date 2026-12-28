"""Independent server inventory. No raw answers or environment variables in receipt."""
from pathlib import Path
import sys,json,time,hashlib
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run(f):
    root=Path('.')
    d=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source={},data={},archives={},jobs={},logs={},checks={},price={})
    for pat in ('*.py','*.md','Drift/*.py','Projection/*.py'):
        for p in root.glob(pat):d['source'][p.as_posix()]=sha(p)
    for k in ['predictions.json','confirm_lock.json','reserve_lock.json','dialog96.third.json','../R7/receipt.json']:
        d['data'][k]=sha(k)
    for stem in ('doc_test96','../R5/doc_ring96','dialog96','reserve96','cal12','natural64'):
        for ext in ('.json','.zip'):d['data'][stem+ext]=sha(stem+ext)
    for k in 'NMBE':
        d['price'][k]=sha('../R6/Price'+('Fix'if k=='B'else '')+k+'/env.json')
        p=Path('Digest'+k+'.json')
        if p.exists():d['archives'][k]=sha(p)
    for fn in root.glob('PJBuildB/*.bin'):d['checks'][fn.as_posix()]=dict(sha=sha(fn),bytes=fn.stat().st_size)
    for env in sorted(root.glob('*/env.json')):
        name=env.parent.name
        docs=sorted(env.parent.glob('i*.json'))
        assert [p.name for p in docs]==[f'i{i:04d}.json'for i in range(len(docs))]
        d['jobs'][name]=dict(env=sha(env),items=[sha(p)for p in docs])
    for p in root.glob('*.log'):
        lines=p.read_text(errors='replace').strip().splitlines()
        d['logs'][p.stem]=dict(sha=sha(p),finished=bool(lines and lines[-1].split()[0]in ('completed','finished')),
          queue=[q for q in lines if q.startswith('end ')])
    with Path(f).open('x')as fp:json.dump(d,fp,ensure_ascii=False,indent=1)
    print(sha(f),len(d['jobs']),sum(len(q['items'])for q in d['jobs'].values()))
if __name__=='__main__':run(sys.argv[1])