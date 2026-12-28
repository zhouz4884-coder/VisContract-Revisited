"""Verify immutable files and run correspondence. Only compact hashes and construction metrics leave this directory."""
from pathlib import Path
import json,sys,hashlib,os
import numpy as np
def sha(f):
    with open(f,'rb') as p:return hashlib.file_digest(p,'sha256').hexdigest()
def r(f):return json.loads(Path(f).read_bytes())
def run():
    root=Path('.')
    report=dict(sources={f.name:sha(f) for f in sorted(root.glob('*.py'))},data={f.name:sha(f) for f in root.glob('*.zip')},
         jobs={},builders={},exceptions={},diag=sha('grad_diag.json'))
    for f in sorted(root.glob('*.log')):
        name=f.stem;d=Path(name);last=f.read_text().splitlines()[-1]
        if name in ('GInfo','Bdoc','Btext'):
            assert 'AssertionError' in last
            report['exceptions'][name]=dict(log=sha(f),last=last);continue
        assert last.startswith('completed '),(name,last)
        if name=='Gdiag':continue
        n=int(last.split()[-1]);bundle=Path(name+'_bundle.json')
        if bundle.exists():
            z=r(bundle)
            assert r(d/'env.json')==z['env'] and len(z['items'])==n
            assert [r(p) for p in sorted(d.glob('i*.json'))]==z['items']
            report['jobs'][name]=dict(n=n,sha=sha(bundle),env=sha(d/'env.json'),log=sha(f))
        else:
            entries=[r(o) for o in sorted(d.glob('[0-9]*.json'))]
            assert n==len(entries)
            cases={}
            errors=[]
            for j,entry in enumerate(entries):
                if 'SSE' in entry:
                    errors.append(entry['SSE'])
                    f0=Path('../LB'+name[1:])/f'{j:03d}_twelve.lkv'
                    assert entry['reference_sha']==sha(f0)
                for k,record in entry['sizes'].items():
                    f1=d/f'{j:03d}_{k}.lkv'
                    assert f1.stat().st_size==record['bytes']
                    if j==0:assert sha(f1)==record['sha']
                    cases.setdefault(k,[]).append([record['bytes'],record['sha']])
            data=dict(cases=cases,n=n,env=r(d/'env.json'))
            if len(errors):
                y=np.array(errors)
                assert np.all(y[:,:,:,1]<=y[:,:,:,0]+1e-3)
                diff=y.sum(axis=(0,1))
                data['sse_reduction']=(1-diff[:,1]/diff[:,0]).tolist();data['sse_total']=diff.tolist()
            report['builders'][name]=data
    report['bytes_total']=sum(f.stat().st_size for f in Path('.').glob('**/*') if f.is_file())
    with open(sys.argv[1],'x') as f:json.dump(report,f,indent=1)
    print(len(report['jobs']),len(report['builders']),report['bytes_total'],sha(sys.argv[1]))
if __name__=='__main__':run()
