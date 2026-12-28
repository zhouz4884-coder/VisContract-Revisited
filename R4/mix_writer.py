"""Bounded late addressability. Constructs physically distinct banks with the same image and prefix.
No questions used; 36 int32 header: [magic,v,N,S,start,*,group,L,(bits<<24 | count)[28]]."""
import sys,math,json,io,zipfile,struct,time,hashlib
from pathlib import Path
sys.path.extend([str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'旧课题再选题'/'机会验证')])
import torch
import bank as b,layerbank as lb,v2_probe as anchor
from bank import write,sha
sets={'front':(15,16,17,18),'middle':(19,20,21,22),'late':(24,25,26,27),'spaced':(20,22,24,26),
      'odd':(21,23,25,27),'earlySpread':(15,18,21,24)}
def plan(n,kind):
    e=math.ceil(n/16);a=math.ceil(n/4)
    if kind in ('twelve','flat','full','dense'):
        return [(m,2 if kind!='dense' else 16) for m in lb.support(n,kind if kind!='dense' else 'bf')]
    name,level=kind.split('-')
    if name in sets:
        rich=set(range(12,15))|set(sets[name])
        return [(e,2) if l<12 else (n,int(level)) if l in rich else (a,2) for l in range(28)]
    if name in ('band','wide','stripes'):
        # 8 late blocks permit access; use remaining space to upgrade precisely four of the eleven rich layers.
        win={'band':(15,16,17,18,19,20,21,22),'wide':(20,21,22,23,24,25,26,27),'stripes':(15,17,19,20,22,24,26,27)}[name]
        rich=set(range(12,15))|set(win)
        key={12,13,14,22} if level=='loc' else {14,20,22,26} if level=='tail' else set()
        return [(e,2) if l<12 else (n,4 if l in key else 2) if l in rich else (a,2) for l in range(28)]
    raise ValueError(kind)
def size(n,s,kind):
    return 144+28*2048*s+sum(lb.bytesv(m,bit,g=128) if bit!=16 else m*2048 for m,bit in plan(n,kind))
def build(d,j,cache,s,e,pos,order,kinds):
    n=e-s;S=s+1;out={}
    base=b''.join(lb.raw(torch.cat((x[0,:,:s],x[0,:,e:]),dim=1)) for pair in cache for x in pair)
    memo={};target=size(n,S,'twelve')
    def part(l,m,bit):
        if (l,m,bit) in memo:return memo[(l,m,bit)]
        ids=order[:m].sort().values if m<n else None
        if ids is not None:assert len(ids)==m
        pair=[]
        for i,x in enumerate(cache[l]):
            v=x[0,:,s:e]
            if ids is not None:v=v.index_select(1,ids)
            pair.append(lb.encode(v,bit,128,i==0,j==0 and bit!=16))
        val=b''.join(pair)
        if bit!=16:memo[l,m,bit]=val
        return val
    for kind in kinds:
        pp=plan(n,kind);ns=[m for m,_ in pp];bits=[bit for _,bit in pp]
        head=struct.pack('<36i',781337,2,n,S,pos,2,128,28,*ns) if all(x==2 for x in bits) else struct.pack('<36i',781338,3,n,S,pos,0,128,28,*[(bit<<24)|m for m,bit in pp])
        path=d/f'{j:03d}_{kind}.lkv';hx=hashlib.sha256()
        with path.open('xb') as f:
            for y in (head,base):f.write(y);hx.update(y)
            for l,(m,bit) in enumerate(pp):
                y=part(l,m,bit);f.write(y);hx.update(y)
        sz=path.stat().st_size
        assert sz==size(n,S,kind)
        if kind not in ('full','dense'):assert sz<=target,(kind,n,sz,target)
        out[kind]=dict(bytes=sz,sha=hx.hexdigest(),counts=ns,bits=bits)
    return out
@torch.inference_mode()
def main():
    dest,source,styles,limit=sys.argv[1:5];kinds=styles.split(',');d=Path(dest);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**b.env(),writer=sha(__file__),argv=sys.argv,src=sha(source)))
    t=time.time();net,proc=b.model()
    print('loaded',round(time.time()-t,1))
    with zipfile.ZipFile(source) as ar:
        rows=json.loads(ar.read('index.json'))[:int(limit)]
        for j,r in enumerate(rows):
            data=ar.read(r['id']+'.jpg');assert hashlib.sha256(data).hexdigest()==r['sha']
            im=b.Image.open(io.BytesIO(data)).convert('RGB');cache,s,e,pos=b.prefix(net,proc,im);n=e-s
            x,ok,_=anchor.feats(cache,s,e,torch.float32)
            stops=[math.ceil(n/16),math.ceil(n*(1-.85)),math.ceil(n*.25)]
            if 'flat' in kinds:stops.append(lb.flatsize(n,2,128))
            order=anchor.block(x,ok,stops)
            z=build(d,j,cache,s,e,pos,order,kinds)
            write(d/f'{j:03d}.json',dict(index=j,id=r['id'],image_sha=r['sha'],N=n,S=s+1,raw_bytes=2048*28*(e+1),sizes=z,anchor=order.tolist()))
            print(j+1,n,round(time.time()-t,1),flush=True)
            del cache,x,order
    print('completed',len(rows))
if __name__=='__main__':main()
