"""Hash small run records; use writer-reported hashes for large pages. Verify files against real lengths."""
import hashlib,json,os,sys
from pathlib import Path
def h(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
root=Path('.')
def read(p):return json.loads(Path(p).read_bytes())
def check(f,z,hash_it=False):
    assert f.stat().st_size==z['bytes'],str(f)
    if hash_it:assert h(f)==z['sha']
    return f.stat().st_size
def main():
    d=dict(sources={p.name:h(p) for p in sorted(root.glob('*.py'))},banks={},runs={})
    for nr in (32,27,48):
        for b in ('build','LB','CF')+(('SP',) if nr!=48 else ()):
            path=Path(b+str(nr));disk=[]
            for i in range(nr):
                item=read(path/f'{i:03d}.json')
                for tag,z in item.get('sizes',item.get('files',{})).items():
                    fp=path/(f'{i:03d}_'+tag+('.bin' if b=='build' else '.lkv'))
                    disk.append(check(fp,z,i==0))
            d['banks'][str(path)]=dict(n=len(disk),bytes=sum(disk),record=h(path/'env.json'))
    disk=[]
    for i in range(96):
        item=read(Path('F0')/f'{i:03d}.json')
        for nm,typ in (('CF96','alc'),('LB96','compact')):
            for tag,z in item[typ].items():disk.append(check(Path(nm)/f'{i:03d}_{tag}.lkv',z,i==0))
        disk.append(check(Path(f'F0/{i:03d}_2g64.bin'),item['baseline'],i==0))
    d['banks']['held']=dict(n=len(disk),bytes=sum(disk),record=h('F0/env.json'))
    native={}
    for name in ('Q3D','Q3T'):
        p=Path(name+'cache');q=Path(name+'Aligned')
        checks=[]
        for f in sorted(p.glob('0*.json')):
            entry=read(f)
            assert entry==read(q/f.name)
            assert h(f.with_suffix('.bin'))==h((q/f.name).with_suffix('.bin'))==entry['sha']
            checks.append(entry)
        native[name]=dict(items=checks,projection=read(q/'projection.json'))
    d['verified_native']=native
    for f in sorted(root.glob('*_bundle.json')):
        name=f.name.removesuffix('_bundle.json')
        job=Path(name);record=read(f)
        assert record['env']==read(job/'env.json') and record['items']==[read(z) for z in sorted(job.glob('i*.json'))]
        assert ('completed '+str(len(record['items'])))==Path(name+'.log').read_text().splitlines()[-1].strip()
        d['runs'][name]=dict(n=len(record['items']),sha=h(f),env_hash=h(job/'env.json'))
    d['byte_total']=sum(q.stat().st_size for q in root.glob('**/*') if q.is_file())
    d['other']={'profile':h('profile.log'),'convtest':h('ConvTest.log'),'tile':h('TileCheck.log')}
    with open(sys.argv[1],'x') as f:json.dump(d,f,indent=2)
    print('verified',len(d['runs']),h(sys.argv[1]))
if __name__=='__main__':main()
