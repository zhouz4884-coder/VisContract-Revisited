"""Physical files are re-read after each read-only replay. No query text in the summary."""
from pathlib import Path
import sys,time,hashlib,json
def j(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def audit(key):
    a=Path('Build'+key);b=Path('Check'+key)
    assert j(b/'env.json')['build']==sha(a/'env.json')
    f={};questions={};totals={}
    for i in range(96):
        pe=j(a/f'i{i:04d}.json');re=j(b/f'i{i:04d}.json');p=a/f'p{i:04d}'
        assert re['qid']==pe['qid'] and sha(p/'question.json')==pe['question']==re['question']
        assert len(pe['storage'])==len(re['storage'])==len(list(p.glob('*.bin')))==13
        questions[str(i)]=pe['question']
        for name,o in pe['storage'].items():
            fn=p/(name+'.bin');v=sha(fn);n=fn.stat().st_size
            assert o['sha']==re['storage'][name]['sha']==v and n==o['bytes']==re['storage'][name]['bytes']
            f[fn.as_posix()]=[v,n];totals[name]=totals.get(name,0)+n
    assert len(f)==96*13 and len(set(totals[k]for k in totals if k not in ('div_intact','div_swap')))==1
    assert totals['div_intact']==totals['div_swap']
    out=Path('storage'+key+'.json')
    with out.open('x')as fp:json.dump(dict(files=f,questions=questions,totals=totals,count=len(f),driver=sha(Path(__file__))),fp,indent=1)
    print('completed',key,len(f),sum(totals.values()),sha(out),flush=True)
if __name__=='__main__':
    for key in sys.argv[1]:
        while not Path('Check'+key+'.log').exists() or not Path('Check'+key+'.log').read_text(errors='replace').strip().endswith('completed 96'):
            if Path('Check'+key+'.log').exists() and 'Traceback (most recent call last)'in Path('Check'+key+'.log').read_text(errors='replace'):
                raise RuntimeError(key+' failed')
            time.sleep(8)
        audit(key)
    print('finished')