"""Offline binary-layout verification, no tensor inference. Check every SP triple cold at direct byte offsets."""
from pathlib import Path
import sys,hashlib,struct,json,os
def h(v):return hashlib.sha256(v).hexdigest()
def check(path):
    with path.open('rb') as f:
        tag,rev,n,s,start,b,g,k,m,stop=struct.unpack('<10i',f.read(40))
        assert (tag,rev,b,g)==(888125,2,2,64)
        prefix=f.read(s*28*2048+k*2)
        layer_hashes=[]
        sizes=[]
        for i in range(28):
            r=n if ((m>>i)&1) else k
            length=r*288+((n+63)//64)*2048
            data=f.read(length);assert len(data)==length
            layer_hashes.append(h(data));sizes.append(r)
        assert not f.read(1)
    return dict(n=n,prefix=h(prefix),mask=m,hashes=layer_hashes,reads=[n if 7<=i<=14 else k for i in range(28)],size=path.stat().st_size)
def run():
    obs=[]
    for n in (32,27):
        for i in range(n):
            base=Path('SP'+str(n))
            t=[check(base/f'{i:03d}_{c}.lkv') for c in ['immediate','middle','spaced']]
            assert len(set(x['size'] for x in t))==1
            assert len(set(x['prefix'] for x in t))==1
            assert all(z['hashes'][:15]==t[0]['hashes'][:15] and z['reads']==t[0]['reads'] for z in t)
            assert len({z['mask'] for z in t})==3
            for z,k in zip(t,[range(15,19),range(19,23),(20,22,24,26)]):
                assert [l for l in range(28) if (z['mask']>>l)&1]==list(range(7,15))+list(k)
            obs.append(dict(family=n,idx=i,shared=h(str([t[0]['prefix'],t[0]['hashes'][:15]]).encode()),bytes_each=t[0]['size'],logical_rows=sum(t[0]['reads'])))
    with open('window_verified.json','x') as f:json.dump(dict(src=h(Path(__file__).read_bytes()),verified=obs),f,indent=1)
    print('completed',len(obs))
if __name__=='__main__':run()
