"""Block decoders: calibration gains apply on both sides at the same set of physical sources."""
from guard12 import *
import external12 as ext
import numpy as np,torch,math,struct
import codec10 as c
from types import SimpleNamespace
GRID=[.25,.5,.8,1.,1.125,1.25,1.5,1.75,2.]
def catalog(tag,codec):
 cells=tag+'_'+codec
 p=plan0(tag+'_'+('rot'if codec=='kivi'else codec))
 if codec=='kivi':
    p=dict(p,layouts={k:[list(map(int,k))for _ in p['price']]for k in ['22','24','42']},codec=codec,unit=cells)
 return p
def split(buf,rule,s,N,bits,delta,codec,dev):
 if codec=='kivi':return ext.split(buf,rule,s,N,bits,delta,dev)
 magic,off,rs,rn,lg,dims=c.header(buf,rule)
 assert (magic,rs,rn,lg)==(80512 if codec=='rot'else 100064,s,N,s+N+delta)
 assert len(bits)==len(dims)
 out=[]
 for i,(h,d,n,k,v)in enumerate(dims):
    assert n==N and [k,v]==bits[i]and h==rule['heads']and d*h*4==rule['price'][i]
    row=[]
    for t,b in enumerate([k,v]):
        size=c.charge(N,d,h,t,b,codec)+2*s*h*d
        payload=memoryview(buf)[off:off+size];off+=size
        assert len(payload)==size
        row.append((H(payload),payload,h,d,b))
    out.append(row)
 assert off==len(buf)
 return out
def scale(raw,i,t,g,h,d,b,s,N,codec,dev):
 if codec=='kivi':return ext.uncol(raw,t,h,d,b,s,N,dev)
 prefix=2*s*h*d
 pre=torch.frombuffer(bytearray(raw[:prefix]),dtype=torch.bfloat16).reshape(1,h,s,d).to(dev)
 z=raw[prefix:]
 if codec=='rot'and b<16:
    k=2*h*d;end=k+2*h*N
    gains=torch.frombuffer(bytearray(z[k:end]),dtype=torch.float16)
    adjusted=(gains.float()*g).half()
    assert torch.isfinite(adjusted).all()
    mat=bytes(z[:k])+c.blob(adjusted)+bytes(z[end:])
    if g==1.:assert mat==z
    img=c.parse_side(mat,dev,h,N,d,b,i,t,'rot')
 else:img=c.parse_side(z,dev,h,N,d,b,i,t,codec)
 return torch.cat((pre,img),2)
def centered(a,s,N,g,codec):
 if g==1.:return a
 n=N if codec=='rtn'else(N//32)*32
 x=a[:,:,s:s+n].float();mu=x.mean(2,keepdim=True)
 y=(mu+(x-mu)*g).bfloat16()
 assert torch.isfinite(y).all()
 return torch.cat((a[:,:,:s],y,a[:,:,s+n:]),2)
class Pack:
 def __init__(self,buf,info,p,co,memo=None):
    self.p=p;self.co=co;self.meta=info;self.memo=memo if memo is not None else {}
    self.dev=p.full[0][0].device;self.raw=buf
    assert H(buf)==info['sha']and len(buf)==info['bytes']
    self.cols=split(buf,p.model.rule,p.s,p.N,info['layout'],p.delta,co,self.dev)
    assert info['header']+sum(info['by_source'])==len(buf)
    assert all(sum(len(v[1])for v in r)==n for r,n in zip(self.cols,info['by_source']))
 def col(self,i,t,g=1.):
    p=self.p;digest,raw,h,d,b=self.cols[i][t];key0=(digest,i,t,self.co,g)
    if key0 not in self.memo:
        if g!=1. and self.co!='rot':
            z=centered(self.col(i,t),p.s,p.N,g,self.co)
        else:z=scale(raw,i,t,g,h,d,b,p.s,p.N,self.co,self.dev)
        self.memo[key0]=z
    return self.memo[key0]
 def blocks(self,sets=((),()),g=(1.,1.)):
    return [tuple(self.col(i,t,g[t] if i in sets[t]else 1.)for t in (0,1))for i in range(len(self.cols))]
 def summary(self):
    p=self.p;stats=[]
    for i,r in enumerate(self.cols):
        for t,(digest,raw,h,d,b)in enumerate(r):
            pre=2*p.s*h*d
            if self.co=='rot':
                ce=2*h*d;gg=2*h*p.N;codes=b*h*d*p.N//8;sc=tail=pad=0
            elif self.co=='rtn':
                w,cols=(d,h*p.N)if t else(p.N,h*d)
                ce=gg=tail=0;pad=(-w%64)*5*cols//8;sc=((w+63)//64)*4*cols
                codes=w*b*cols//8
            else:
                n=p.N//32*32;ce=gg=pad=0;tail=2*(p.N-n)*h*d;sc=n*h*d//8;codes=n*h*d*b//8
            assert pre+ce+gg+codes+sc+tail+pad==len(raw)
            stats.append([i,t,b,digest,pre,ce,gg,codes,sc,tail,pad])
    return stats
def store(out,buf,cost,bits,mode):
 h=H(buf);path=out/(h+'.bin')
 if not path.exists():save(path,buf)
 assert hfile(path)==h
 return dict(sha=h,bytes=len(buf),by_source=cost,header=len(buf)-sum(cost),layout=bits,mode=mode)
def encode(p,co,names,out,verify=True,reencode=False):
 pl=catalog(p.model.tag,co);records={};meta={}
 if co=='kivi':
    cols,log=ext.build(p,verify);meta['upstream']=log
    for n in names:
        bits=pl['layouts'][n];buf,cost,prices=ext.dump(p,bits,cols)
        records[n]=store(out,buf,cost,bits,'KIVI')
    assert records['24']['bytes']==records['42']['bytes']
 else:
    sh=c.Shelf(p,co)
    for n in names:
        v=pl['layouts'][n]
        if reencode:
            # Independent re-encoding of gain fields for both K and V at global sources only.
            for method in ['IP','NORM']:
                raw,cost=sh.encode(v,'LS')
                buf=bytearray(raw);offset=len(buf)-sum(cost);checks=[]
                for i,(k,w)in enumerate(v):
                    for t,b in enumerate((k,w)):
                        h,d=p.full[i][t].shape[1::2]
                        offset+=p.s*2*h*d
                        size=c.charge(p.N,d,h,t,b,'rot')
                        if i in pl['glob']:
                            _,u,ls,no,ip,n0,tiny=c.fields(sh.prepared[i,t],i,t,b)
                            gain=c.choose(ls,no,ip,method,b,d)[0]
                            low=offset+2*h*d;high=low+2*h*p.N
                            buf[low:high]=c.blob(gain)
                            expected=c.inflate(sh.prepared[i,t][0],u,gain,i,t)
                            actual=c.parse_side(buf[offset:offset+size],sh.dev,h,p.N,d,b,i,t,'rot')
                            assert torch.equal(expected,actual)
                            checks.append([i,t,b,int((gain!=ls.half()).sum()),int(n0),int(tiny)])
                        offset+=size
                assert offset==len(buf)==len(raw)
                name=n+'_'+('IPboth'if method=='IP'else'NORM')
                records[name]=store(out,bytes(buf),cost,v,method)
                meta[name]=dict(ls=H(raw),segments=checks)
        else:
            buf,cost=sh.encode(v,'LS')
            info=store(out,buf,cost,v,'LS')
            x=Pack(direct(out/(info['sha']+'.bin')).read_bytes(),info,p,co)
            assert all(torch.equal(a,b)for pair,reference in zip(x.blocks(),sh.layout(v,'LS'))for a,b in zip(pair,reference))
            del x
            records[n]=info
    if not reencode:assert records['12']['bytes']==records['21']['bytes']
    else:
        for m in ('IPboth','NORM'):assert records['12_'+m]['bytes']==records['21_'+m]['bytes']
 return records,meta
def contraction(p,codec):
 if codec!='rot':return {}
 sh=c.Shelf(p,'rot');rows=[]
 for i,kv in enumerate(p.full):
    for t,x in enumerate(kv):
        for b in (1,2):
            y=sh.col(i,t,b,'LS')
            mu,v,_=sh.prepared[i,t];ix,u,ls,no,ip,z,tiny=c.fields(sh.prepared[i,t],i,t,b)
            den=v.square().sum(-1);ok=den>0
            def metrics(g):
                off=g.to(torch.float16).float()
                k=c.inflate(mu,u,off,i,t)
                assert torch.isfinite(k).all()
                v0=(x[:,:,p.s:].float()-mu.float())
                f=((k.float()-mu.float())*v0).sum(-1)/v0.square().sum(-1).clamp_min(1e-30)
                vals=f[ok].double()
                if vals.numel()==0:return None
                return [float(vals.mean()),float(vals.std(unbiased=False)),*torch.quantile(vals,torch.tensor([.05,.5,.95],device=x.device,dtype=torch.float64)).tolist()]
            rows.append(dict(owner=i,side=t,bit=b,n=ok.numel(),degenerate=int(z),tiny=int(tiny),mult=c.mult(b,x.size(-1)),LS=metrics(ls),FIX=metrics(ls.half().float()*c.mult(b,x.size(-1))),IP=metrics(ip),NORM=metrics(no)))
 return rows
