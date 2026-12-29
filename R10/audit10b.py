"""Post-run. Only names from the local R10 workers ledger. Never inspects data outside the R10 run."""
from base10 import *
from collections import Counter
import subprocess
from preaudit10 import fingerprint
def audit(job):
    prior=rd('Preaudit/verified.json')
    def content(p):
        k=str(p.relative_to(P))
        if k in prior:
            a,h=prior.pop(k)
            assert fingerprint(p)==a,k
            return h
        return digest(p)
    d=P/job;d.mkdir()
    by=(P/'workers.jsonl').read_bytes();(d/'workers.jsonl').write_bytes(by)
    rows=[json.loads(v)for v in by.splitlines()]
    started={v['label']:v for v in rows if v['type']=='start'}
    ended={v['label']:v for v in rows if v['type']=='end'}
    assert len(started)==len(ended)and started.keys()==ended.keys()and len(rows)==2*len(started)
    durations=[];sources={};binaries={};large={}
    for label,x in started.items():
        assert label.isalnum()and not (P/label).is_symlink()
        assert digest(x['cmd'][0])==x['code'][x['cmd'][0]],(label,x['cmd'])
        rt=ended[label];n=nb=0
        for p in [Path(label+'.log')]+list((P/label).rglob('*')):
            if p.is_dir():continue
            p=p.absolute()
            assert p.resolve()==p and p.is_relative_to(P) and (p.parent==P or p.is_relative_to(P/label))
            k=str(p.relative_to(P))
            if p.suffix in ['.log','.json','.jsonl','.txt','.csv','.tsv']:sources[k]=digest(p)
            elif p.suffix=='.bin':
                nb+=p.stat().st_size;n+=1
                binaries[k]=dict(bytes=p.stat().st_size,sha=content(p))
            else:large[k]=dict(bytes=p.stat().st_size,sha=content(p))
        durations.append(dict(job=label,card=x['gpu'],uuid=x['uuid'],cmd=x['cmd'],library=x['library'],start=x['utc'],stop=rt['utc'],
          seconds=rt['seconds'],rc=rt['rc'],n=n,bytes=nb))
        print(label,n,nb,flush=True)
    assert not prior
    for key,a in [('sources',sources),('packets',binaries),('artifacts',large),('runs',durations)]:
        write(d/(key+'.json'),a)
    write(d/'host.json',dict(earlier=digest('Preaudit/verified.json'),prior=rd('host10.json'),sha=digest('workers.jsonl'),script=digest(__file__),gpus=
        subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.used','--format=csv'],text=True)))
    print('completed',len(durations),len(sources),len(binaries))
if __name__=='__main__':audit(sys.argv[1])