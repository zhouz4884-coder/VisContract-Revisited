"""Real column compression; immutable gain overrides. Codec id follows the data, never the question."""
import numpy as np,torch,math,struct,functools
from base10 import *
import bits
DT=torch.bfloat16
def blob(t):return t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
@functools.lru_cache(None)
def rot(d,i,side,device):
    assert d in (128,256,512)
    a=np.ones((1,1),np.float32)
    while len(a)<d:a=np.vstack((np.hstack((a,a)),np.hstack((a,-a))))
    signs=np.random.default_rng(81228+1009*i+side).choice([-1.,1.],d)
    return torch.tensor((signs[:,None]*a)/math.sqrt(d),device=device,dtype=torch.float32)
@functools.lru_cache(None)
def centers(b,dev):
    x=torch.as_tensor(bits.codebook(b),device=dev)
    return x,(x[1:]+x[:-1])*.5
@functools.lru_cache(None)
def mult(b,d):
    if b==1:return 1./(1/d+(1.-1/d)*2/math.pi)
    if b!=2:return 1.
    levels=bits.codebook(b)
    bounds=(levels[:-1]+levels[1:])/2
    prob=np.diff(np.array([0.]+[.5*math.erfc(-float(x)/math.sqrt(2))for x in bounds]+[1.]))
    return float(1/(prob@levels.astype(float)**2))
def rtn_price(n,d,h,side,b):
    width=d if side else n;cols=h*(n if side else d)
    pad=(-width)%64
    return cols*((width+pad)//64*4+(width*b+pad*5)//8) if (width*b+pad*5)%8==0 else cols*((width+pad)//64)*4+cols*(width*b+pad*5)//8
def charge(n,d,h,side,b,codec):
    if b==16:return 2*h*n*d
    if codec=='rtn':return rtn_price(n,d,h,side,b)
    return h*(2*d+2*n+n*d*b//8)
def vrt(x,side,b):
    # Pad on the actual group axis, exclude padding from min/max and quantization.
    v=x if side else x.transpose(-2,-1);width=v.size(-1);pad=(-width)%64
    z=torch.nn.functional.pad(v.float(),(0,pad)).reshape(-1,64)
    if pad:
        keep=(width+pad)//64
        valid=(torch.arange(64,device=x.device)[None,:]+64*(torch.arange(len(z),device=x.device)[:,None]%keep))<width
        lo=z.masked_fill(~valid,torch.inf).amin(-1);hi=z.masked_fill(~valid,-torch.inf).amax(-1)
    else:lo=z.amin(-1);hi=z.amax(-1)
    a=lo.half();s=((hi-lo)/((1<<b)-1)).half()
    const=hi==lo;under=(~const)&(s==0)
    s[under]=2.**-24
    assert torch.isfinite(a).all()and torch.isfinite(s).all()
    codes=((z-a.float()[:,None])/s.float().masked_fill(const,1)[:,None]).round().clamp_(0,(1<<b)-1).byte()
    codes[const]=0
    if pad:codes.masked_fill_(~valid,0)
    rebuilt=(codes.float()*s.float()[:,None]+a.float()[:,None]).to(DT).view(*v.shape[:-1],width+pad)[...,:width]
    nb=codes.numel()//(width+pad)*pad*(5-b)//8
    # bit planes, little-endian; extra zero bits reserve worst-case tail for a constant tariff
    by=blob(a)+blob(s)+bits.bitpack(codes.cpu().numpy(),b)+bytes(nb)
    return by,(rebuilt if side else rebuilt.transpose(-2,-1)).contiguous(),dict(const=int(const.sum()),under=int(under.sum()),pad=pad,extra=nb)
def prep(x,i,side):
    mu=x.float().mean(-2,keepdim=True).to(DT)
    v=(x.float()-mu.float())@rot(x.shape[-1],i,side,x.device)
    t=v/v.square().mean(-1,keepdim=True).sqrt().clamp_min(1.e-12)
    return mu,v,t
def fields(state,i,side,b):
    mu,v,t=state;vals,cuts=centers(b,v.device)
    idx=torch.bucketize(t,cuts,out_int32=True)
    u=vals[idx];r=(u*v).sum(-1,keepdim=True);v2=v.square().sum(-1,keepdim=True);u2=u.square().sum(-1,keepdim=True).clamp_min(1.e-12)
    ls=r/u2;ip=v2/r.clamp_min(1.e-12);norm=(v2/u2).sqrt()
    assert torch.isfinite(v).all()and (r>=0).all()
    return idx,u,ls,norm,ip,(v2==0).sum(),((v2>0)&(r<1.e-12)).sum()
def choose(ls,norm,ip,method,b,d):
    if method=='LS':g=ls
    elif method=='IP':g=ip
    elif method=='NORM':g=norm
    elif method=='CONST12':g=ls.half().float()*mult(b,d)
    elif method.startswith('L'):g=ls+(ip-ls)*(int(method[1:])/8)
    else:raise ValueError(method)
    stored=g.half()
    assert torch.isfinite(stored).all(),('non-finite FP16 scale',b,d,method)
    return stored,g
def effective(i,side,b,mode,G,R=()):
    if side or i not in G:return 'LS'
    if mode=='IP12':return 'IP'if b<=2 else'LS'
    if mode=='R':return 'IP'if i in R else'LS'
    if mode=='OTHER':return 'LS'if i in R else'IP'
    if mode in ('CONST12','RTN','SHIFT'):return 'LS'
    if mode=='L0':return 'LS'
    if mode=='L8':return 'IP'
    return mode
def inflate(mu,u,g,i,side):
    return ((u*g.float())@rot(u.shape[-1],i,side,u.device).T+mu.float()).to(DT)
def parse_side(raw,device,h,n,d,b,i,side,codec,constant=False):
    assert len(raw)==charge(n,d,h,side,b,codec)
    def take(start,count,dtype=torch.float16):
        return torch.frombuffer(bytearray(raw[start:start+count*2]),dtype=dtype).to(device)
    if b==16:return take(0,h*n*d,DT).view(1,h,n,d)
    if codec=='rtn':
        width=d if side else n;cols=h*(n if side else d);pad=(-width)%64;ng=cols*((width+pad)//64)
        a=take(0,ng).float();s=take(2*ng,ng).float()
        end=4*ng+8*ng*b
        assert not any(raw[end:])
        data=bits.bitread(raw[4*ng:end],b)
        q=torch.from_numpy(data).to(device).view(ng,64)
        x=(a[:,None]+s[:,None]*q.float()).to(DT).view(cols,width+pad)[:,:width]
        return (x.view(1,h,n,d)if side else x.reshape(1,h,d,n).transpose(-2,-1)).contiguous()
    j=h*d*2;t=j+2*h*n
    mu=take(0,h*d,DT).view(1,h,1,d)
    gain=take(j,h*n).view(1,h,n,1)
    if constant and b<=2:gain=(gain.float()*mult(b,d)).half()
    arr=bits.bitread(raw[t:],b)
    ids=torch.as_tensor(arr.astype(np.int32),device=device).view(1,h,n,d)
    return inflate(mu,centers(b,device)[0][ids],gain,i,side)
class Shelf:
    """Per-input scope. Each source block is decoded once per unique payload."""
    def __init__(self,p,codec='rot',directory=None):
        self.p=p;self.m=p.model;self.codec=codec;self.n=p.N;self.s=p.s;self.ids=self.m.rule['owner'];self.G=self.m.rule['sources']['global']
        self.S=len(self.m.rule['price']);self.d=Path(directory)if directory else None
        self.cache={};self.prepared={};self.raw={};self.columns={};self.prefix={};self.seen={}
        self.dev=p.full[0][0].device
        self.width=[z//min(self.m.rule['price'])for z in self.m.rule['price']]
        for i,pair in enumerate(p.full):
            for side,x in enumerate(pair):
                assert x.dtype==DT and x.size(2)==self.s+self.n
                self.prefix[i,side]=blob(x[:,:,:self.s])
    def col(self,i,side,b,mode='LS',R=()):
        p=self.p;const=not side and i in self.G and b<=2 and mode=='CONST12'
        act=effective(i,side,b,mode,self.G,R)if b!=16 else 'LS'
        sig=(i,side,b,act);tag=sig+(const,)
        if tag in self.cache:return self.cache[tag]
        X=p.full[i][side];x=X[:,:,self.s:];h,d=x.shape[1::2]
        if sig not in self.raw:
            extra={}
            if b==16:raw=blob(x);y=x
            elif self.codec=='rtn':raw,y,extra=vrt(x,side,b)
            else:
                if (i,side)not in self.prepared:self.prepared[i,side]=prep(x,i,side)
                st=self.prepared[i,side]
                idx,u,ls,norm,ip,z,t=fields(st,i,side,b)
                g,exact=choose(ls,norm,ip,act,b,d)
                raw=blob(st[0])+blob(g)+bits.bitpack(idx.byte().cpu().numpy(),b)
                y=inflate(st[0],u,g,i,side)
                extra=dict(zero=int(z),tiny=int(t),scale_sha=H(blob(g)),gain_error_max=float((exact-g.float()).abs().max()),
                           mean=float(g.float().mean()),gmin=float(g.min()),gmax=float(g.max()))
            assert len(raw)==charge(self.n,d,h,side,b,self.codec)
            if self.d is not None:
                k=self.d/('c%d_%d_%d_%s.bin'%sig);k.parent.mkdir(exist_ok=True,parents=True)
                with k.open('xb')as f:f.write(raw)
                check=k.read_bytes();assert check==raw;raw=check
            self.raw[sig]=raw
            self.columns[str(sig)]=dict(bytes=len(raw),sha=H(raw),**extra)
            v=parse_side(raw,self.dev,h,self.n,d,b,i,side,self.codec)
            assert torch.equal(y,v),(i,side,b,act)
            self.cache[sig+(False,)]=torch.cat((X[:,:,:self.s],v),dim=2)
        if const:
            z=parse_side(self.raw[sig],self.dev,h,self.n,d,b,i,side,self.codec,True)
            self.cache[tag]=torch.cat((X[:,:,:self.s],z),2)
        return self.cache[tag]
    def layout(self,v,m,R=()):
        return [tuple(self.col(i,q,b,m,R)for q,b in enumerate(pair))for i,pair in enumerate(v)]
    def encode(self,v,m,R=()):
        p=self.p;mode=80512 if self.codec=='rot'else 100064
        header=[mode,1,len(self.ids),self.S,self.s,self.n,p.start+getattr(p,'delta',0),2]+self.ids
        parts=[];cost=[]
        for i,(k,b)in enumerate(v):
            h,d=p.full[i][0].shape[1::2];header+=[h,d,self.n,k,b];per=0
            for q,bits0 in enumerate((k,b)):
                self.col(i,q,bits0,m,R)
                act=effective(i,q,bits0,m,self.G,R)if bits0!=16 else 'LS'
                part=self.raw[i,q,bits0,act]
                parts.extend((self.prefix[i,q],part));per+=len(self.prefix[i,q])+len(part)
            cost.append(per)
        z=struct.pack('<%di'%len(header),*header)+b''.join(parts)
        assert len(z)==sum(cost)+4*len(header)
        return z,cost

def header(raw,rule):
    magic,ver,n,S,s,N,logical,rank=struct.unpack_from('<8i',raw)
    assert magic in (80512,100064)and ver==1 and n==len(rule['owner']) and S==len(rule['price'])and rank==2
    assert list(struct.unpack_from('<'+str(n)+'i',raw,32))==rule['owner']
    dims=[struct.unpack_from('<5i',raw,32+4*n+20*i)for i in range(S)]
    return magic,4*(8+n+5*S),s,N,logical,dims
def blocks(raw,rule,mode='LS',device='cuda',memo=None):
    magic,off,s,N,logical,dims=header(raw,rule);S=len(dims);out=[];codes=[]
    codec='rtn' if magic==100064 else 'rot'
    for i,(h,d,nn,bk,bv)in enumerate(dims):
        assert 4*h*d==rule['price'][i]and h==rule['heads']and nn==N
        cols=[];codes.append([bk,bv])
        for side,b in enumerate([bk,bv]):
            n=s*h*d*2;m=charge(N,d,h,side,b,codec)
            const=bool(mode=='CONST12'and b<=2 and not side and i in rule['sources']['global'])
            k=(i,side,b,h,d,s,N,codec,H(memoryview(raw)[off:off+n+m]),const)if memo is not None else None
            if memo is None or k not in memo:
                pre=torch.frombuffer(bytearray(raw[off:off+n]),dtype=DT).view(1,h,s,d).to(device)
                img=parse_side(raw[off+n:off+n+m],device,h,N,d,b,i,side,codec,const)
                y=torch.cat((pre,img),2)
                if memo is not None:memo[k]=y
            cols.append(y if memo is None else memo[k]);off+=n+m
        out.append(tuple(cols))
    assert off==len(raw)
    return (s+N,out),codes,logical
def units(w,v):return sum(ww*sum(a)for ww,a in zip(w,v))
def file_key(layout,mode,G,R=()):
    return key([layout,[effective(i,0,p[0],mode,G,R)for i,p in enumerate(layout)]])
def store_one(sh,folder,layout,mode,R=(),keep=True):
    raw,cost=sh.encode(layout,mode,R);h=H(raw)
    path=Path(folder)/(h+'.bin');path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open('xb')as o:o.write(raw)
    x=path.read_bytes();assert H(x)==h
    pk,codes,pos=blocks(x,sh.m.rule,mode,sh.dev)
    assert codes==layout and pos==sh.p.start+getattr(sh.p,'delta',0)
    assert all(torch.equal(x,y)for pair,orig in zip(pk[1],sh.layout(layout,mode,R))for x,y in zip(pair,orig))
    v=dict(sha=h,bytes=len(raw),by_source=cost,header=len(raw)-sum(cost),cap=units(sh.width,layout),mode=mode,layout=layout)
    return pk,v
def test():
    from tempfile import TemporaryDirectory
    from itertools import product
    from types import SimpleNamespace as O
    torch.manual_seed(223);torch.set_num_threads(1)
    total=0
    with TemporaryDirectory()as td:
        for d,N,codec in [(256,70,'rot'),(512,64,'rot'),(128,79,'rot'),(256,65,'rtn'),(512,127,'rtn'),(256,64,'rtn')]:
            full=[tuple(torch.randn(1,2,N+3,d).bfloat16()for _ in range(2))]
            full[0][0][0,0,3:,0]=.1;full[0][1][0,0,3]=.1
            rule={'owner':[0,0],'price':[8*d],'heads':2,'sources':{'global':[0]}}
            p=O(full=full,N=N,s=3,start=N+3,delta=-2,model=O(rule=rule))
            sh=Shelf(p,codec);cost0=None
            for k,b in product(range(1,6),repeat=2):
                for m in (['RTN']if codec=='rtn'else ['LS','IP','IP12','CONST12','NORM','L3']):
                    pk,a=store_one(sh,td,[[k,b]],m)
                    o=a['bytes']-(k+b)*d*2*N//8
                    if cost0 is None:cost0=o
                    assert cost0==o;total+=1
            assert torch.allclose(rot(d,0,0,'cpu')@rot(d,0,0,'cpu').T,torch.eye(d),atol=1e-6)
    print('check',total)
if __name__=='__main__':test()
