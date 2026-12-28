"""R5 single-file visual prefix. No answer requires an outside visual row.
Data: header 52+4L bytes, BF16 nonvisual prefix, K2 K-meta V2 V-meta for each layer.
RoPE has already been applied before storing K. Text positions use logical indices."""
from pathlib import Path
import torch,struct,math,hashlib
import bank as b
def nbytes(n,h,d):
    return h*(n*d//2+4*(math.ceil(n/128)*d+n*math.ceil(d/128)))
def width(N,H,D,nlayers,g,k):
    m=math.ceil(N/16)
    bound=(nlayers-g*k)*nbytes(N,H,D)+g*k*nbytes(m,H,D)
    # Direct monotone capacity inversion without assuming divisibility of a group.
    lo,hi=m,N
    while lo<hi:
        x=(lo+hi+1)//2
        if nlayers*nbytes(x,H,D)<=bound:lo=x
        else:hi=x-1
    return lo
def raw(v):return v.contiguous().cpu().view(torch.uint8).numpy().tobytes()
def save(p,cache,s,e,pos,subsets,memo):
    L=len(cache);_,H,U,D=cache[0][0].shape;N=e-s;S=U-N
    assert D%4==0
    ns=[N if x[1] is None else x[1].numel() for x in subsets]
    hdr=struct.pack('<'+str(13+L)+'i',387715,1,L,H,D,N,S,s,pos,2,128,0,0,*ns)
    digest=hashlib.sha256()
    with p.open('xb') as f:
        def add(blob):f.write(blob);digest.update(blob)
        add(hdr)
        if 'text' not in memo:memo['text']=b''.join(raw(torch.cat([x[0,:,:s],x[0,:,e:]],1)) for pair in cache for x in pair)
        add(memo['text'])
        for i,(tag,ids) in enumerate(subsets):
            if (tag,i) not in memo:
                a=[]
                for side,x in enumerate(cache[i]):
                    y=x[0,:,s:e].contiguous()
                    if ids is not None:y=y.index_select(1,ids)
                    z,q,_=b.codec(y,2,128,not side)
                    assert torch.isfinite(q).all()
                    a.append(raw(z));a.append(raw(q))
                memo[(tag,i)]=b''.join(a)
            add(memo[(tag,i)])
    size=len(hdr)+L*4*H*S*D+sum(nbytes(n,H,D) for n in ns)
    assert size==p.stat().st_size
    return dict(bytes=size,sha=digest.hexdigest(),counts=ns,raw=4*H*L*U*D)
class File:
    def __init__(self,path):
        data=bytearray(path.read_bytes());hdr=struct.unpack_from('<13i',data)
        magic,v,L,H,D,N,S,s,pos,bit,group,_,_=hdr
        assert (magic,v,bit,group)==(387715,1,2,128)
        self.ns=struct.unpack_from('<'+str(L)+'i',data,52)
        self.length=len(data);self.pos=pos;self.s=s;self.S=S;self.n=N
        self.L=L;self.H=H;self.D=D
        self.buf=torch.frombuffer(data,dtype=torch.uint8).cuda()
        off=52+4*L
        def view(dims,tp):
            nonlocal off
            end=off+math.prod(dims)*tp.itemsize
            x=self.buf[off:end].view(tp).reshape(dims)
            off=end;return x
        self.prefix=view((L,2,H,S,D),b.DT)
        self.vals=[]
        for n in self.ns:
            self.vals.append((view((H,n,D//4),torch.uint8),view((H,math.ceil(n/128),D,2),torch.float16),
                   view((H,n,D//4),torch.uint8),view((H,n,math.ceil(D/128),2),torch.float16)))
        assert off==self.length==self.buf.untyped_storage().nbytes()
    def read(self,i):
        kc,km,vc,vm=self.vals[i]
        return b.expand(kc,km,2,128,True),b.expand(vc,vm,2,128,False)
