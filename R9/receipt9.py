"""Reconcile immutable worker records, files and model receipts without any private paths."""
from recheck import *
from collections import Counter
def run(snapshot,out):
    p=Path(snapshot);d=Path(out);d.mkdir(exist_ok=True);assert not any(d.iterdir())
    a=c.read(p/'ledger.json')
    m=c.read(p/'origin.json')
    for k,h in m.items():assert c.digest(S/k)==h,k
    packet=c.read(p/'packets.json')
    seen=set();notes=[]
    for r in a:
        job=r['label'];assert job not in seen;seen.add(job)
        prog=r['cmd'][0]
        if Path(prog).exists():assert c.digest(prog)==r['sha'],prog
        notes.append(dict(r,cmd=' '.join(r['cmd'])))
        if job in ['Truth','Put54','Put45','PutMain','PutPress','HoldWrite','IPWrite']or job.endswith('write')or job.startswith(('Cross','Factor')):
            for src in (S/job).glob('i*.json'):
                z=c.read(src)
                for key,f in z['files'].items():
                    raw=packet[f"{job}/files/{z['index']}/{key}.bin"]
                    assert all(f[k]==raw[k]for k in ['sha','bytes'])
    write(d,'runs',notes)
    fee=[]
    for g in ['0','1']:
        rows=[x for x in a if x['gpu']==g]
        assert len({x['uuid']for x in rows})==1
        secs=sum(x['seconds']for x in rows)
        bad=sum(x['seconds']for x in rows if x['rc'])
        fee.append(dict(gpu=g,uuid=rows[0]['uuid'],n=len(rows),failed=sum(bool(x['rc'])for x in rows),hours=secs/3600,failed_hours=bad/3600))
    write(d,'cost',fee)
    print(len(m),len(packet),sum(x['bytes']for x in packet.values()),[x['label']for x in a if x['rc']],fee)
    print(c.read(p/'weights.json').keys())
if __name__=='__main__':run(*sys.argv[1:])