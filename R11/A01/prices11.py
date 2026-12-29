"""CPU-only. Check immutable raw ledgers against serialized bytes and active layer geometry, on the experiment disk."""
from pathlib import Path
import struct,hashlib,csv,json,os,sys,time
from datetime import datetime
from postbank11 import wait_for
def sha(f):
    x=Path(f);assert x.absolute()==x.resolve(strict=True),x
    with x.open('rb')as v:return hashlib.file_digest(v,'sha256').hexdigest()
def read(f):
    assert Path(f).absolute()==Path(f).resolve(strict=True)
    return json.loads(Path(f).read_bytes())
def cost(n,h,d,b,key,codec):
    if b==16:return n*h*d*2
    assert 1<=b<=5
    if codec=='rot':return 2*(n+d)*h+n*h*d*b//8
    t,ncol=(n,h*d)if key else(d,h*n)
    return ((t+63)//64)*4*ncol+(t*b+(-t%64)*5)*ncol//8
def verify_file(path,m,plan,info,tag):
    assert path.stat().st_size==m['bytes']
    assert path.stem==m['sha']==sha(path)
    a=datetime.fromisoformat(info['questions_bound_after_archive']).timestamp()-path.stat().st_mtime
    assert a>=-0.01,a
    with path.open('rb')as f:
        codec=plan['codec']
        mg,ver,L,S,s,N,z,r=struct.unpack('<8i',f.read(32))
        assert mg=={'rot':80512,'rtn':100064}[codec]and (ver,r)==(1,2)
        assert L==len(plan['owner'])and S==len(plan['width'])
        assert s==info['s']and N==info['N']and z==s+N+info['rope_delta']
        assert list(struct.unpack('<%di'%L,f.read(4*L)))==plan['owner']
        cost0=0
        for i in range(S):
            h,d,n,k,v=struct.unpack('<5i',f.read(20))
            assert 4*h*d==plan['price'][i] and [k,v]==m['layout'][i] and n==N
            assert h==dict(B=1,E=2,N=2,M=2,Q=4)[tag]
            assert d==(128 if tag=='Q'else 512 if tag in 'BE'and i in plan['glob'] else 256)
            assert m['by_source'][i]==4*s*h*d+cost(n,h,d,k,True,codec)+cost(n,h,d,v,False,codec)
            cost0+=plan['width'][i]*(k+v)
        assert m['cap']==cost0 and m['header']==f.tell() and m['bytes']==sum(m['by_source'])+f.tell()
    return a
def main(d,job):
    wait_for(job)
    root=Path(job);tag=job[4];t0=time.monotonic();dest=Path(d);dest.mkdir()
    allow=Path('../../R10/allow10.json').resolve(strict=True)
    assert sha(allow)=='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
    dev=read(allow)['dev']
    assert len(dev)==48==len({a['parent']for a in dev})
    assert read(root/'env.json')['proof']==sha('predictions.full.lock.json')
    by={};nfiles=0;size=0
    with (dest/'files.csv').open('x',newline='')as f:
        wr=csv.writer(f);wr.writerow('cell j layout rule cap bytes ratio effective_bpe effective_bpe_visual_part bytes_table_F32 amortized_table_48 same_hash_as_zero sha physical'.split())
        for j,w in enumerate(dev):
            src=root/f'i{j:02d}.json';z=read(src)
            assert (z['j'],z['idx'],z['src'],z['qids'])==(j,w['i'],w['src'],w['qids'])
            meta=dict(sha=sha(src),verified=0,bytes=0,binding_min=1.e30,arrays=0)
            for cell,portion in z['archive'].items():
                for head in z['geometry'][cell]:
                    q=root/'geometry'/cell/head['path']
                    assert sha(q.with_suffix('.npz'))==head['detail'] and sha(q.with_suffix('.json'))==head['meta']
                    meta['arrays']+=1
                pl=read(Path('layouts')/cell/'plan.json');fit=read(Path('layouts')/cell/'calibration.json')
                table=4*sum(len(t)for t in fit['all']['C'].values())
                records=portion['files'];bf=records['BF']['0']['bytes'];seen=set()
                assert set(records)==set(pl['layouts'])|{'BF'}
                nelem=z['N']*sum(pl['price'])//2
                for name,g in records.items():
                    assert name=='BF'or set(g)==set(pl['reads'][name])
                    for mode,item in g.items():
                        assert name=='BF'or item['layout']==pl['layouts'][name]
                        if mode not in ('IP','IP1'):assert item['sha']==g['0']['sha']
                        assert g['0']['bytes']==item['bytes']
                        digest=item['sha'];new=digest not in seen
                        if new:
                            path=root/'store'/str(j)/cell/(digest+'.bin')
                            meta['binding_min']=min(meta['binding_min'],verify_file(path,item,pl,z,tag))
                            meta['verified']+=1;meta['bytes']+=item['bytes'];seen.add(digest)
                        b=item['bytes'];fixed=item['header']+z['s']*sum(pl['price'])
                        asset=table if mode in ('0','ZERO','C','-C','AVG1') else 0
                        wr.writerow([cell,j,name,mode,item['cap'],b,b/bf,8*b/nelem,8*(b-fixed)/nelem,asset,asset/48,digest==g['0']['sha'],digest,int(new)])
                for panel in pl['panels'].values():
                    lows=panel['V']+panel['K']
                    actual=[records[x]['0']['bytes']for x in lows]
                    assert len(set(actual))==1
                    assert records[panel['H']]['0']['bytes']-actual[0]==z['N']*min(pl['price'])*pl['d']//32
                assert records['12']['0']['bytes']==records['21']['0']['bytes']==records['CF']['0']['bytes']
            by[j]=meta;nfiles+=meta['verified'];size+=meta['bytes']
            print(j,meta['verified'],size,round(time.monotonic()-t0,1),flush=True)
    with (dest/'summary.json').open('x')as f:json.dump(dict(verified=nfiles,physical=size,files_sha=sha(dest/'files.csv'),bank=job,pages=by,seconds=time.monotonic()-t0),f)
    print('completed',nfiles,size,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
