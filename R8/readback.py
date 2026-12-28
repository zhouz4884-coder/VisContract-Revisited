"""Reopen every archive after inference. Only sizes and SHA go into the evidence file."""
from pathlib import Path
import time,sys,json,hashlib
def read(f):return json.loads(Path(f).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def one(tag):
    a,b=Path('Bank'+tag),Path('Talk'+tag)
    assert read(b/'env.json')['origin']==sha(a/'env.json')
    rows=[];t0=time.time()
    for i in range(96):
        x=read(a/f'i{i:04d}.json');y=read(b/f'i{i:04d}.json')
        assert x['src']==y['src']and x['qids']==y['qids']
        path=a/f'p{i:04d}';v={}
        assert len(list(path.glob('*.bin')))==len(x['storage'])==len(y['storage'])==15
        for k,h in x['storage'].items():
            p=path/(k+'.bin');val=dict(sha=sha(p),bytes=p.stat().st_size)
            assert val==y['storage'][k]and h['sha']==val['sha']and h['bytes']==val['bytes']
            v[k]=val
        rows.append(v)
    f=Path('Digest'+tag+'.json')
    with f.open('x')as g:json.dump(dict(tag=tag,script=sha(__file__),rows=rows),g)
    print('verified',tag,len(rows)*len(v),sum(m['bytes']for r in rows for m in r.values()),sha(f),time.time()-t0,flush=True)
if __name__=='__main__':
    for t in sys.argv[1]:
        log=Path('Talk'+t+'.log')
        while not (log.is_file() and log.read_text(errors='replace').strip().endswith('completed 96')):
            if log.exists()and 'Traceback (most recent call last)'in log.read_text(errors='replace'):raise RuntimeError(t)
            time.sleep(8)
        one(t)
    print('finished')