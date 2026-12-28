"""On the GPU host. Hash every raw JSON, original plan, source and input, including dependencies from R6."""
from pathlib import Path
import hashlib,json,sys,time
def digest(f):
    with Path(f).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def run(name):
    p=Path('.')
    d=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),sources={},data={},runs={},log={},w10={},stores={},queues={})
    for f in list(p.glob('*.py'))+list(p.glob('*.md'))+list(p.glob('LCKV/*.py')):
        d['sources'][f.as_posix()]=digest(f)
    for base in ('doc_test96','chart_test96','doc_new96','../R5/doc_ring96'):
        for ext in ('.zip','.json'):d['data'][base+ext]=digest(base+ext)
    for n in ['predictions.json','physical_lock.json','../R6/receipt_extended.json']:d['data'][n]=digest(n)
    for k in 'NMBE':
        f='../R6/Price'+('Fix' if k=='B'else '')+k+'/env.json'
        d['data'][f]=digest(f)
        d['stores'][k]=digest('storage'+k+'.json')
    for f in [*p.glob('LCKV/*.json'),*p.glob('w10/*'),'WTrial.log']:
        d['w10'][str(f)]=digest(f)
    for f in sorted(p.glob('*/env.json')):
        name0=f.parent.name
        raw=sorted(f.parent.glob('i*.json'))
        assert [x.name for x in raw]==[f'i{i:04d}.json'for i in range(len(raw))]
        d['runs'][name0]=dict(env=digest(f),items=[digest(x)for x in raw])
    for f in p.glob('*.log'):
        x=f.read_text(errors='replace').strip().splitlines()
        d['log'][f.stem]=dict(sha=digest(f),finished=bool(x and x[-1].split()[0]in ('complete','completed','finished')))
        if x and x[-1]=='finished':
            d['queues'][f.stem]=[q for q in x if q.startswith('end ')]
    with Path(name).open('x',encoding='utf8')as f:json.dump(d,f,ensure_ascii=False,indent=1)
    print(digest(name),len(d['runs']),sum(len(x['items'])for x in d['runs'].values()))
if __name__=='__main__':run(sys.argv[1])