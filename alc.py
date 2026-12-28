"""ALC layer layouts, including short/long windows with irreversible row removal.
Only one compressed file is loaded at a time. No float visual states persist between calls."""
from pathlib import Path
import time,sys,math,json,struct
import torch,triton
import triton.language as tl
import packed_read as pr
import thinstore as t
from bank import DT,write,sha,expand
@triton.jit
def _anchor_k(KC,KM,MAP,OUT,n,ng,WIDTH:tl.constexpr):
    h=tl.program_id(1)
    z=tl.program_id(0)*WIDTH+tl.arange(0,WIDTH)
    row=z//128
    live=row<n
    orig=tl.load(MAP+row,live,0).to(tl.int32)
    bits=(tl.load(KC+(h*n*128+z)//4,live,0).to(tl.int32)>>((z%4)*2))&3
    m=((h*ng+orig//64)*128+z%128)*2
    y=tl.load(KM+m,live,0).to(tl.float32)+bits.to(tl.float32)*tl.load(KM+m+1,live,0).to(tl.float32)
    tl.store(OUT+h*n*128+z,y,live)
@triton.jit
def _anchor_v(VC,VM,OUT,n,WIDTH:tl.constexpr):
    h=tl.program_id(1)
    z=tl.program_id(0)*WIDTH+tl.arange(0,WIDTH)
    live=z<n*128
    off=h*n*128+z
    bits=(tl.load(VC+off//4,live,0).to(tl.int32)>>((z%4)*2))&3
    m=(off//64)*2
    y=tl.load(VM+m,live,0).to(tl.float32)+bits.to(tl.float32)*tl.load(VM+m+1,live,0).to(tl.float32)
    tl.store(OUT+off,y,live)
class Vault(pr.File):
    def __init__(self,p):
        raw=bytearray(Path(p).read_bytes())
        tag,rev,self.n,self.S,self.pos,self.bit,self.g,self.B,self.lo,self.hi=struct.unpack('<10i',raw[:40])
        assert (tag,rev,self.bit,self.g)==(888125,1,2,64)
        self.length=len(raw)
        self.buf=torch.frombuffer(raw,dtype=torch.uint8).to('cuda')
        off=40
        def view(shape,tp):
            nonlocal off
            end=off+math.prod(shape)*tp.itemsize
            y=self.buf[off:end].view(tp).reshape(shape)
            off=end;return y
        self.pt=view((28,2,4,self.S,128),DT)
        self.order=view((self.B,),torch.int16)
        self.counts=[self.n if self.lo<=i<self.hi else self.B for i in range(28)]
        self.vals=[]
        for n in self.counts:
            self.vals.append([view((4,n,32),torch.uint8),view((4,math.ceil(self.n/64),128,2),torch.float16),
                      view((4,n,32),torch.uint8),view((4,n,2,2),torch.float16)])
        assert off==self.length==self.buf.untyped_storage().nbytes()
    def fetch(self,i,ids=None,ref=False):
        if self.lo<=i<self.hi:return super().fetch(i,ids,ref)
        assert ids is None
        a,b,c,d=self.vals[i];n=self.B
        if ref:
            km=b.index_select(1,self.order.long()//64).float()
            y=t.expand(c,d,self.bit,self.g,False,None)
            import bank
            return (bank.unpack_codes(a,2).float()*km[...,1]+km[...,0]).to(DT),y
        out=torch.empty((2,4,n,128),device='cuda',dtype=DT)
        grid=(triton.cdiv(n*128,512),4)
        _anchor_k[grid](a,b,self.order,out[0],n,math.ceil(self.n/64),WIDTH=512,num_warps=4)
        _anchor_v[grid](c,d,out[1],n,WIDTH=512,num_warps=4)
        return out[0],out[1]
    def verify(self):
        for i,n in enumerate(self.counts):
            choices=[None]
            if n==self.n:choices.append(torch.tensor([n-1,1,0,63,64,n//2],device='cuda'))
            for ids in choices:
                x,y=self.fetch(i,ids);u,w=self.fetch(i,ids,True)
                assert torch.equal(x,u) and torch.equal(y,w)
class Contract:
    def __init__(self,p,style,ref=False):
        self.p=p;self.name=style;self.ref=ref;self.pre=True;self.ids=None;self.masks={};self.reads=0
        self.pivot=14
        if style.endswith('17'):self.pivot=17
        self.retrieval=style.startswith(('route','tight','decode','prefill','rand','rank','blend','period','partial'))
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;p=self.p
        n=p.counts[i];w=q.shape[-2];assert q.shape[0]==1
        ids=self.ids if i>self.pivot and n==p.n else None
        if (self.name=='prefill' and not self.pre) or (self.name=='decode' and self.pre):ids=None
        if self.name=='fixed' and i>self.pivot and n==p.n:ids=p.order.long()
        if self.name=='static' and n==p.n:ids=p.order.long()
        if self.name=='period' and i in (20,24):ids=None
        A,B=p.fetch(i,ids,self.ref);z=A.shape[1]
        K=torch.cat([A[None],p.pt[i,0][None],k],2)
        V=torch.cat([B[None],p.pt[i,1][None],v],2)
        if self.pre:self.reads+=z
        if self.pre and i==self.pivot and self.retrieval:
            assert z==p.n
            score=t.score(q[0],A,K[0,:,z:],kw['scaling'])
            budget=p.B if self.name!='tight' else math.ceil(p.B/2)
            if self.name=='rand':score=torch.roll(score,p.n//2,0)
            if self.name=='blend':
                cuts=p.order.long()[::4]
                score=score.index_fill(0,cuts,torch.inf)
            self.ids=t.choose(score,budget)
        key=(z,w,K.shape[2])
        if key not in self.masks:self.masks[key]=t.mk_mask(1,w,K.shape[2],[])
        return t.ORIG(mod,q,K,V,self.masks[key],**kw)
def answer(net,tk,page,ts,kind,ref=False,cap=24):
    ctl=Contract(page,kind,ref)
    a,f=t.forward(net,tk,page,ts,[kind],ctl,cap)
    return a[kind],f,ctl.reads
if __name__=='__main__':
    pr.File=Vault;pr.get_answer=answer
    pr.main()
