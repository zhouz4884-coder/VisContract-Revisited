"""Produce a local-only research record archive. Never walks the repository or parent directories."""
from base10 import *
import zipfile,re
def include():
    root={p for p in P.glob('*')if p.is_file()and p.suffix in ('.py','.json','.md')}
    for name in ['kit','layouts','measurements/final','measurements/geometry','verified_final','results/WeightCheck','results/RTVerify','results/AuditFinal','results/Mon10','results/LiveRTM','results/Preaudit']:
        p=P/name;assert p.resolve()==p
        for f in p.rglob('*'):
            if f.is_file()and (f.suffix in ('.py','.md','.jsonl','.log','.json','.txt','.svg','.png','.csv')or f.name=='SHA256SUMS'):root.add(f)
    for k in rd(P/'results/AuditFinal/sources.json'):
        f=P/'results'/k; assert f.is_relative_to(P/'results')and '..'not in f.parts
        root.add(f)
    for k in ['tests/synthetic.json','tests/historical.json','verification/second/confirmation.json']:root.add(P/k)
    for f in sorted(root):
        assert f.is_file()and f.resolve()==f and f.is_relative_to(P)
        yield f.relative_to(P).as_posix()
def build(name):
    assert re.fullmatch('[A-Za-z0-9_]+',name)
    dst=P/(name+'.zip')
    assert not dst.exists()
    source=rd('results/AuditFinal/sources.json')
    seen={}
    with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED,compresslevel=3)as z:
        for k in include():
            data=(P/k).read_bytes()
            sha=H(data);seen[k]=sha
            if k.startswith('results/') and k[8:]in source:assert sha==source[k[8:]]
            z.writestr('R10/'+k,data)
        z.writestr('R10/EVIDENCE_SHA256.json',json.dumps(seen,ensure_ascii=False,sort_keys=True,indent=1))
    with zipfile.ZipFile(dst)as z:
        assert all(H(z.read('R10/'+k))==h for k,h in seen.items())
        assert json.loads(z.read('R10/EVIDENCE_SHA256.json'))==seen
    write(name+'.receipt.json',dict(count=len(seen),bytes=dst.stat().st_size,archive_sha=digest(dst),readback=True,raw_records=len(source)))
    print(rd(name+'.receipt.json'))
if __name__=='__main__':build(sys.argv[1])