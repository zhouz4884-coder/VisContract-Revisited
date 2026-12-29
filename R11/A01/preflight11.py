"""Protect all previous artifacts; bind the old inputs to the existing R10 receipts."""
import json,sys,os,hashlib,time,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
def regular(p):
    assert p.resolve(strict=True)==p and p.is_relative_to(root)and p.is_file(),p.name
    return p
def sha(p):
    with regular(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(regular(p).read_bytes())
def write(p,x):
    with p.open('x',encoding='utf-8')as f:json.dump(x,f,ensure_ascii=False,indent=1)
def main():
    start=time.time();a=root/'R10';dep=here/'deps'
    allow=regular(a/'allow10.json');protocol=regular(a/'protocol.lock.json')
    assert sha(protocol)=='a8a8a4182ed1afdfb79cd0bdd4566f87ec81835bb1f6c1bbabfa30686b065649'
    assert sha(allow)==read(protocol)['sources']['allow10.json']=='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
    w=read(allow);bound=read(here/'deps11.json')
    for fn,h in bound.items():
        assert fn.endswith('.py')and Path(fn).name==fn
        source=a/fn;assert sha(source)==h,fn
        data=source.read_bytes()
        if fn=='base10.py':
            data=data.replace(b'P=Path(__file__).resolve().parent\n',b"P=Path(__file__).resolve().parents[3]/'R10'\n")
            assert b'parents[3]'in data
        target=dep/fn
        if not target.exists():target.write_bytes(data)
        assert regular(target).read_bytes()==data
    for folder in ['models','tf_new','timm_lib','catalog','protocol.md','predictions.json']:
        src=root/'R6'/folder;assert src.resolve(strict=True)==src
        target=here/folder
        if not target.exists():target.symlink_to(src)
        assert target.resolve(strict=True)==src
    sys.path.insert(0,str(dep))
    import base10 as b
    assert b.W==w and b.P==a
    assert len(w['dev'])==48 and len(w['cal'])==12
    assert [u['group']for u in w['dev']]==['DEV2']*24+['DEV1']*24
    for field in ('src','parent'):
        assert len({x[field]for x in w['dev']+w['cal']})==60
    assert len(set([x['qid'].split(':')[-1]for x in w['cal']]+[q.split(':')[-1] for x in w['dev']for q in x['qids']]))==108
    write(here/'inputs11.json',dict(allow=sha(allow),original_protocol=sha(protocol),deps={f:sha(dep/f)for f in bound},
          python=sys.version,device=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.total,driver_version,name','--format=csv'],text=True),start=start))
    seen={}
    for tg in 'BEMNQ':
        folder=a/('RiskQ/reference'if tg=='Q'else 'Cal'+tg)
        lk=read(folder/'cal.lock.json');assert lk['protocol']==sha(protocol)
        known=[]
        for j in range(12):
            n=f'i{j:04d}.json';r=read(folder/n)
            assert sha(folder/n)==lk['digests'][n]and r['src']==w['cal'][j]['src']and 1<=r['T']<=4
            assert sha(folder/f'c{j:02d}.pt')==r['tensor']
            if tg!='Q':assert w['spec'][tg]['cal'][j]['T']==r['T']
            known.append({k:r[k]for k in ['src','T','history','N','s','tensor']})
        seen[tg]=known
        print(tg,'cal',len(known),flush=True)
    write(here/'cal11.json',seen)
    refs=read(here/'layout11_history.json')['units']
    for label,u in refs.items():
        for k,h in (u.get('cf_files')or {}).items():
            assert k.startswith('results/Risk')and '..'not in k
            assert sha(a/k.removeprefix('results/'))==h
    # Only selected files. No other archives are listed.
    costs={}
    for j,m in enumerate(w['dev']):
        assert j==m['j']
        b.image(j);b.qmeta(j)
        for tag in 'BENM':
            x=m['i'];bank=root/'R8'/('Bank'+tag)
            rec=read(bank/f'i{x:04d}.json');data=rec['storage']['full'];source=regular(bank/f'p{x:04d}/full.bin')
            assert rec['src']==m['src']and rec['qids']==m['qids'] and sha(source)==data['sha']
            costs.setdefault(tag,[]).append((rec['N'],rec['s'],source.stat().st_size))
    write(here/'preflight11.json',dict(start=start,end=time.time(),measures=costs,files=7*12,code=sha(here/'preflight11.py')))
    print('completed')
if __name__=='__main__':main()