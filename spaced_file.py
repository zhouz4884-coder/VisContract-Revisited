"""Materialize noncontiguous ALC from the *compressed* bank in an offline job. K scales remain tied to original row groups.
The revised 40-byte header stores the exact layer bitmask."""
from pathlib import Path
import os,sys,struct,torch,numpy as np,json,time,math
import thinstore as t
from bank import write,sha,DT
def table(style):
    return set(range(7,15))|{'immediate':{15,16,17,18},'middle':{19,20,21,22},'spaced':{20,22,24,26}}[style]
def convert(path,out,styles):
    raw=bytearray(path.read_bytes())
    tag,rev,n,s,pos,b,g,k=struct.unpack('<8i',raw[:32])
    assert (tag,rev,b,g)==(871223,1,2,64)
    off=32
    def view(shape,tp):
        nonlocal off
        end=off+math.prod(shape)*tp.itemsize
        arr=torch.frombuffer(raw,dtype=tp,count=math.prod(shape),offset=off).reshape(shape)
        off=end;return arr
    a=[]
    for i in [0,1]:
        codes=view((28,4,n,128*b//8),torch.uint8)
        meta=view((28,4,math.ceil(n/g),128,2) if i==0 else (28,4,n,128//g,2),torch.float16)
        outside=view((28,4,s+1,128),DT)
        a.append((codes,meta,outside))
    idx=view((k,),torch.int16).long().sort().values
    assert off==len(raw) and idx.min()>=0 and idx.max()<n and idx.unique().numel()==k
    d={}
    def byt(x):return x.contiguous().view(torch.uint8).numpy().tobytes()
    outside=byt(torch.stack([a[0][2],a[1][2]],1));full=[];narrow=[]
    for i in range(28):
        full.append(b''.join(byt(z[i]) for w in a for z in w[:2]))
        narrow.append(b''.join([byt(a[0][0][i].index_select(1,idx)),byt(a[0][1][i]),
            byt(a[1][0][i].index_select(1,idx)),byt(a[1][1][i].index_select(1,idx))]))
    for name in styles:
        mask=table(name);lo=sum(1<<j for j in mask);hi=-1;p=Path(str(out)+'_'+name+'.lkv')
        with p.open('xb') as f:
            f.write(struct.pack('<10i',888125,2,n,s+1,pos,b,g,k,lo,hi));f.write(outside);f.write(byt(idx.short()))
            for i in range(28):f.write(full[i] if i in mask else narrow[i])
        expected=len(raw)+8-(28-len(mask))*(n-k)*288
        assert p.stat().st_size==expected
        d[name]=dict(lo=lo,hi=hi,bytes=expected,sha=sha(p))
    return d
if __name__=='__main__':
    out,src,num,styles=sys.argv[1:5];d=Path(out);d.mkdir(exist_ok=False)
    torch.set_num_threads(2);t0=time.time()
    write(d/'env.json',dict(code=sha(__file__),argv=sys.argv))
    for j in range(int(num)):
        path=Path(src)/f'{j:03d}_2g64.bin'
        st=convert(path,d/f'{j:03d}',styles.split(','))
        write(d/f'{j:03d}.json',dict(input=sha(path),files=st))
        print(j+1,round(time.time()-t0,2))
    print('completed',int(num))
