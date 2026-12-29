"""Run in the remote R9 directory. Snapshot a completed launch log and content receipts. No credentials, answers or model files transferred here."""
from pathlib import Path
import json,hashlib,time,sys,platform,subprocess
from collections import Counter
import core9 as c
def run(dest):
    d=Path(dest);d.mkdir(exist_ok=False)
    logs=Path('workers.jsonl').read_bytes()
    (d/'workers.jsonl').write_bytes(logs)
    events=[json.loads(line) for line in logs.splitlines()]
    jobs={r['label']:r for r in events if r['type']=='start'}
    done={r['label']:r for r in events if r['type']=='end'}
    assert jobs.keys()==done.keys() and len(events)==2*len(done)
    entries=[];cost={};bins={};w={};support={}
    for label,z in jobs.items():
        for k,h in z['code'].items():
            if k==z['cmd'][0]:assert c.digest(k)==h,(label,k)
        rc=done[label]['rc'];out=Path(label+'.log')
        assert out.exists()
        files=[p for p in Path(label).rglob('*')if p.is_file()]
        record=[out]+[p for p in files if p.suffix in ['.json','.txt','.tsv','.csv','.jsonl']]
        assert all(not p.is_symlink()for p in record)
        for p in record:support[str(p)]=c.digest(p)
        total=0;n=0
        for p in files:
            if p.suffix=='.bin':
                bins[str(p)]={'sha':c.digest(p),'bytes':p.stat().st_size}
                total+=p.stat().st_size;n+=1
        rec=dict(label=label,gpu=z['gpu'],uuid=z['uuid'],utc=z['utc'],end=done[label]['utc'],rc=rc,
           seconds=done[label]['seconds'],library=z['library'],cmd=z['cmd'],sha=z['code'][z['cmd'][0]],packets=n,bytes=total)
        entries.append(rec)
        env=Path(label)/'env.json'
        if env.exists():
            h=c.read(env)
            if 'key'in h and 'weight_files'in h and h['key']not in w:
                key=h['key'];origin=Path('models')/h['prior']['repo']
                if origin.exists():
                    w[key]=c.read('Weights9/'+key+'.json')
                    assert all(w[key][f]['size']==v for f,v in h['weight_files'].items())
    w['Q']=c.read('Weights9/Q.json')
    assert set(w)==set('BENMQ')
    c.write(d/'packets.json',bins);c.write(d/'weights.json',w)
    c.write(d/'ledger.json',entries);c.write(d/'origin.json',support)
    c.write(d/'host.json',dict(python=sys.version,os=platform.platform(),python_path=sys.executable,
        script=c.digest(__file__),created=time.time(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv'],text=True)))
    print('completed',len(entries),len(bins),len(support),list(w))
if __name__=='__main__':run(sys.argv[1])