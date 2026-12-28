"""One-page runtime. On-device buffer = the whole .lkv file, no other visual input.
Components are expanded into a bounded single-layer tempor­ary. Selected mode directly touches the chosen code rows only."""
from pathlib import Path
import math,sys,time,json,struct,os
import torch
import triton
import triton.language as tl
import thinstore as t
from bank import DT,expand,write,sha
@triton.jit
def _kv_rows(KC,KM,VC,VM,INDEX,OUT,n,rows,groups,
             BITS:tl.constexpr,GROUP:tl.constexpr,SUBSET:tl.constexpr,WIDTH:tl.constexpr):
    h=tl.program_id(1)
    off=tl.program_id(0)*WIDTH+tl.arange(0,WIDTH)
    i=off//128
    col=off%128
    keep=i<rows
    if SUBSET:
        j=tl.load(INDEX+i,keep,0)
    else:j=i
    elem=(h*n+j)*128+col
    pos=elem//(8//BITS)
    sh=(col%(8//BITS))*BITS
    mask=(1<<BITS)-1
    k=(tl.load(KC+pos,keep,0).to(tl.int32)>>sh)&mask
    v=(tl.load(VC+pos,keep,0).to(tl.int32)>>sh)&mask
    km=((h*groups+j//GROUP)*128+col)*2
    vm=elem//GROUP*2
    key=tl.load(KM+km,keep,0).to(tl.float32)+k.to(tl.float32)*tl.load(KM+km+1,keep,0).to(tl.float32)
    val=tl.load(VM+vm,keep,0).to(tl.float32)+v.to(tl.float32)*tl.load(VM+vm+1,keep,0).to(tl.float32)
    tl.store(OUT+h*rows*128+off,key,keep)
    tl.store(OUT+(h+4)*rows*128+off,val,keep)

class File:
    def __init__(self,p):
        raw=bytearray(Path(p).read_bytes());hd=struct.unpack('<36i',raw[:144])
        magic,rev,self.n,self.S,self.pos,self.bit,self.g,L,*self.counts=hd
        assert magic==781337 and rev==2 and L==28
        self.length=len(raw);self.buf=torch.frombuffer(raw,dtype=torch.uint8).to('cuda')
        off=144
        def view(shape,tp):
            nonlocal off
            end=off+math.prod(shape)*tp.itemsize
            z=self.buf[off:end].view(tp).reshape(shape)
            off=end;return z
        self.pt=view((28,2,4,self.S,128),DT)
        vals=[]
        for n in self.counts:
            parts=[]
            for k in (0,1):
                if self.bit==16:parts.extend([view((4,n,128),DT),None])
                else:
                    parts.extend([view((4,n,16*self.bit),torch.uint8),
                      view((4,math.ceil(n/self.g),128,2) if k==0 else (4,n,128//self.g,2),torch.float16)])
            vals.append(parts)
        self.vals=vals
        assert self.buf.untyped_storage().nbytes()==off==self.length
        self.B=math.ceil(self.n/4)
    def fetch(self,i,ids=None,ref=False):
        n=self.counts[i];a,b,c,d=self.vals[i]
        if self.bit==16:
            return (a,c) if ids is None else (a.index_select(1,ids),c.index_select(1,ids))
        if ref:return expand(a,b,self.bit,self.g,True,ids),expand(c,d,self.bit,self.g,False,ids)
        rows=n if ids is None else ids.numel();out=torch.empty((2,4,rows,128),device='cuda',dtype=DT)
        if rows:
            _kv_rows[(triton.cdiv(rows*128,512),4)](a,b,c,d,self.buf if ids is None else ids,out,n,rows,math.ceil(n/self.g),
                      BITS=self.bit,GROUP=self.g,SUBSET=ids is not None,WIDTH=512,num_warps=4)
        return out[0],out[1]
    def verify(self):
        for i in range(28):
            n=self.counts[i]
            if n==0:continue
            for x in (None,torch.tensor([n-1,0,n//2,min(n-1,self.g),n//4],device='cuda')):
                k,v=self.fetch(i,x);a,b=self.fetch(i,x,True)
                assert torch.equal(k,a) and torch.equal(v,b) and torch.isfinite(a).all() and torch.isfinite(b).all(),(i,n)
class Single:
    def __init__(self,page,name,ref=False):
        self.p=page;self.name=name;self.pre=True;self.ids=None
        self.reads=0;self.ref=ref;self.masks={}
        self.pivot=14
        if name.endswith('17'):self.pivot=17
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        p=self.p;i=mod.layer_idx
        w=q.shape[-2]
        n=p.counts[i];assert q.shape[0]==1
        ids=self.ids if i>self.pivot and n==p.n else None
        if self.name.startswith('prefill') and not self.pre:ids=None
        if self.name.startswith('decode') and self.pre:ids=None
        A,B=p.fetch(i,ids,self.ref)
        z=A.shape[1]
        if self.pre:self.reads+=z
        K=torch.cat([A[None],p.pt[i,0][None],k],2)
        V=torch.cat([B[None],p.pt[i,1][None],v],2)
        if self.pre and i==self.pivot and self.name not in ('all','no_bias'):
            assert n==p.n
            budget=p.B
            if self.name=='tight':budget=math.ceil(n/8)
            if self.name=='fixed':self.ids=(torch.arange(budget,device='cuda')*4).clamp_max(n-1)
            else:self.ids=t.choose(t.score(q[0],A,K[0,:,z:],kw['scaling']),budget)
        # Early representative multiplier applies only to static compressed groups.
        modbias=0<n<p.n and self.name!='no_bias'
        key=(z,w,K.shape[2],modbias)
        if key not in self.masks:
            mask=t.mk_mask(1,w,K.shape[2],[])
            if modbias:mask[:,:,:,:z]=math.log(p.n/n)
            self.masks[key]=mask
        return t.ORIG(mod,q,K,V,self.masks[key],**kw)
def get_answer(net,tk,page,tokens,policy,ref=False,cap=24):
    ctl=Single(page,policy,ref);out,logits=t.forward(net,tk,page,tokens,[policy],ctl,cap)
    return out[policy],logits,ctl.reads
@torch.inference_mode()
def main():
    name,fdir,qs,style,choices,lim=sys.argv[1:7]
    d=Path(name);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),engine=sha(t.__file__),script=sha(__file__),argv=sys.argv,qsha=sha(qs)))
    tk,net=t.init();start=time.time();print('loaded',flush=True)
    rows=t.questions(qs)[:int(lim)]
    plans=[q.split(':') for q in choices.split(',')]
    for j,u in enumerate(rows):
        meta={};answers=[dict(key=x['id'],output={},reads={}) for x in u['qs']]
        for code,pol in plans:
            path=Path(fdir)/f"{u['index']:03d}_{code}.lkv"
            page=File(path);m=dict(bytes=page.length,sha=sha(path),N=page.n,S=page.S,counts=page.counts)
            if j==0:page.verify();m['checked']=True
            for a,y in zip(u['qs'],answers):
                ts=t.suffix(tk,a['q'],style)
                for kind in pol.split('+'):
                    key=code+'-'+kind
                    ans,lg,r=get_answer(net,tk,page,ts,kind)
                    if j==0 and y is answers[0]:
                        rep,ref,rr=get_answer(net,tk,page,ts,kind,True)
                        assert ans==rep and torch.equal(lg,ref) and r==rr
                    y['output'][key]=ans;y['reads'][key]=r
            meta[code]=m;del page
        write(d/f'i{j:04d}.json',dict(id=u['id'],N=m['N'],B=m['S'],cost=meta,rows=answers))
        print(j+1,round(time.time()-start,2),flush=True)
    print('completed',len(rows),flush=True)
if __name__=='__main__':main()
