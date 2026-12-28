"""Export only question outputs, controls and metadata. Reader has already checked every file hash."""
import json,sys,hashlib,zipfile
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def j(p):return json.loads(p.read_bytes())
def exp(v):
    r=Path('R'+v);w=Path('W'+v)
    for task in (r,w):
        assert Path(str(task)+'.log').read_text().strip().splitlines()[-1].startswith('completed ')
    env=j(r/'env.json');old=j(w/'env.json')
    assert env['vision_removed'] and env['source']==sha(w/'env.json') and env['script']==old['script']
    its=sorted(r.glob('i*.json'));dirs=sorted(w.glob('p*/page.json'));items=[]
    assert len(its)==len(dirs)==sum(int(k.split(':')[2])-int(k.split(':')[1]) for k in old['argv'][5].split(','))
    for ix,(f,p) in enumerate(zip(its,dirs)):
        assert f.stem==f'i{ix:04d}' and p.parent.name==f'p{ix:04d}'
        obj=j(f);meta=j(p);ref=j(p.with_name('reference.json'))['rows']
        assert all(meta[k]==obj[k] for k in ('cost','N','src','tag')) and obj['index']==meta['ordinal']
        for key in ('s','e','pos','peak_build','all_serialization_ms','original_H','original_D'):obj[key]=meta[key]
        assert len(ref)==len(meta['questions'])==len(obj['rows'])
        obj['evidence']={h.name:sha(h) for h in (f,p,p.with_name('reference.json'))}
        for a,b,c in zip(obj['rows'],meta['questions'],ref):
            assert a['qid']==b['qid']==c['qid'] and c['replay'] is not None
            assert set(b)=={'tokens','qid'} and len(b['tokens'])>0
            a['replay']=c['replay'];a['native']=c['native'];a['length']=len(b['tokens'])
        for key,arm in obj['cost'].items():
            if 'alias' in arm:
                assert arm['sha']==obj['cost'][arm['alias']]['sha']
                assert all(x['output'][key]==x['output'][arm['alias']]for x in obj['rows'])
                continue
            assert arm['bytes']==(p.parent/(key+'.bin')).stat().st_size
        items.append(obj)
    return dict(env=env,writer=old,items=items)
p=Path('Files_'+'_'.join(sys.argv[1:])+'.zip')
with zipfile.ZipFile(p,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for t in sys.argv[1:]:
        pack=exp(t)
        print(t,len(pack['items']))
        z.writestr('Files'+t+'.json',json.dumps(pack,ensure_ascii=False))
print(p,p.stat().st_size,sha(p))