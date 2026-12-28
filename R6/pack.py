"""Bundle only completed inference runs. Keep source, content hashes and label-free generation evidence."""
from pathlib import Path
import json,sys,hashlib,zipfile
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def j(p):return json.loads(p.read_bytes())
def bundle(name):
    d=Path(name);meta=d/'env.json';env=j(meta)
    files=sorted(d.glob('i*.json'));assert files
    assert [f.name for f in files]==[f'i{i:04d}.json' for i in range(len(files))]
    if name.startswith('Main'):assert len(files)==192
    obj=dict(env=env,items=[j(x)for x in files],attestation=dict(env=h(meta),items=[h(x)for x in files]))
    if Path(name+'.log').exists():
        log=Path(name+'.log')
        assert log.read_text().strip().splitlines()[-1].startswith('completed')
        obj['attestation']['log']=h(log)
    return obj
if __name__=='__main__':
    out=Path('bk_'+'_'.join(sys.argv[1:])+'.zip')
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for name in sys.argv[1:]:
            rec=bundle(name);data=json.dumps(rec,ensure_ascii=False,separators=(',',':')).encode()
            z.writestr(name+'.json',data);print(name,len(rec['items']),hashlib.sha256(data).hexdigest()[:12])
    print(out.name,out.stat().st_size,h(out))