"""KIVI external target. Only six audited, pure torch functions; no Triton import or compiled backend."""
import ast,torch,hashlib,struct
from types import SimpleNamespace
from guard12 import D,H,key
AUTH='72380af9dcc931547367deb00117dc2cbd5d1ebf'
def author():
 b=(D/'src/kivi_ref.py').read_bytes()
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==AUTH
 names='quant_and_pack_kcache quant_and_pack_vcache unpack_and_dequant_kcache unpack_and_dequant_vcache pack_tensor unpack_tensor'.split()
 tree=ast.parse(b)
 f=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name in names]
 assert [v.name for v in f]==names and all(not v.decorator_list for v in f)
 ns={'torch':torch};exec(compile(ast.Module(body=f,type_ignores=[]),'KIVI_876b4d2','exec'),ns)
 return SimpleNamespace(**{n:ns[n] for n in names})
up=author()
def raw(t):return t.contiguous().view(torch.uint8).cpu().numpy().tobytes()
def pack(indices,b,axis):
 x=indices.movedim(axis,-1).contiguous().int()
 nb=32//b;q=x.reshape(*x.shape[:-1],-1,nb)
 y=torch.bitwise_left_shift(q,torch.arange(nb,device=x.device,dtype=torch.int32)*b).sum(-1,dtype=torch.int32)
 return y.movedim(-1,axis).contiguous()
def unpack(z,b,axis):
 x=z.movedim(axis,-1).contiguous();c=torch.arange(0,32,b,device=x.device,dtype=torch.int32)
 y=((x[...,None]>>c)&((1<<b)-1)).flatten(-2)
 return y.movedim(-1,axis).contiguous()
def encode(x,side,b,audit=False):
 # x is the full common compressed part of visual positions. No prefix.
 assert x.ndim==4 and x.size(2)%32==x.size(3)%32==0 and b in [2,4]
 X=x.to(torch.float16).contiguous();assert torch.isfinite(X).all()
 axis=2+side
 Y=X.movedim(axis,-1).contiguous().unflatten(-1,(-1,32))
 lo=Y.amin(-1,keepdim=True);hi=Y.amax(-1,keepdim=True)
 sc=(hi-lo)/((1<<b)-1)
 assert torch.isfinite(sc).all()
 zero=(sc==0);uf=zero&(hi!=lo)
 safe=torch.where(uf,torch.full_like(sc,2.**-24),sc)
 code=((Y-lo)/torch.where(safe==0,1.,safe)).clamp(0,(1<<b)-1).round().int()
 code=torch.where(safe==0,0,code)
 ix=code.flatten(-2).movedim(-1,axis).contiguous()
 c=pack(ix,b,axis);m=lo if side else lo.permute(0,1,3,4,2).contiguous()
 s=safe if side else safe.permute(0,1,3,4,2).contiguous()
 valid=unpack(c,b,axis);assert torch.equal(valid,ix)
 rec=dict(n=X.numel(),bits=b,side=side,zero=int(zero.sum()),underflow=int(uf.sum()),cross=bool(audit),dmax=0.,code_diff=0)
 if audit:
    a=up.quant_and_pack_vcache if side else up.quant_and_pack_kcache
    d=up.unpack_and_dequant_vcache if side else up.unpack_and_dequant_kcache
    old,ds,dm=a(X,32,b);ref=d(old,ds,dm,32,b)
    assert torch.equal(m,dm) and (torch.where(ds!=0,s,ds)==ds).all()
    mask=(ds!=0).expand(*ds.shape[:axis+1],32,*ds.shape[axis+2:]).reshape(X.shape)
    bad=unpack(old,b,axis)!=ix
    assert not (bad&mask).any()
    rec.update(code_diff=int(bad.sum()),old_sha=H(raw(old)),old_nonfinite=int((~torch.isfinite(ref)).sum()),old_match=bool(torch.equal(c,old)))
    got=decode(c,s,m,b,side)
    assert torch.equal(got[mask],ref[mask])
    if not zero.any():assert torch.equal(c,old)and torch.equal(got,ref)
    rec.update(dmax=float((got[mask]-ref[mask]).abs().max())if mask.any()else 0.)
 return c,s,m,rec
def decode(c,s,m,b,side):
 y=unpack(c,b,side+2).half();dims=y.shape
 return (y.unflatten(2+side,(-1,32))*s+m).reshape(dims)
def build(p,check):
 # Coalesce sources with equal head width to amortize scalar loops of the upstream packing oracle.
 n=p.N//32*32;assert n>0
 by={};cols={};stats=[]
 for i,(k,v) in enumerate(p.full):by.setdefault(tuple(k.shape[1::2]),[]).append(i)
 for shape,ss in by.items():
  for side in (0,1):
   x=torch.cat([p.full[i][side][:,:,p.s:p.s+n]for i in ss],0)
   for b in (2,4):
    c,s,m,log=encode(x,side,b,check);stats.append(dict(**log,owners=ss,dim=shape[1]))
    for t,i in enumerate(ss):
        orig=p.full[i][side]
        cols[i,side,b]=b''.join([raw(orig[:,:,:p.s]),raw(c[t]),raw(s[t]),raw(m[t]),raw(orig[:,:,p.s+n:])])
    del c,s,m
   del x
 return cols,stats
def dump(p,bits,cols):
 n=p.N//32*32;owner=p.model.rule['owner']
 hdr=[120032,1,len(owner),len(p.full),p.s,p.N,p.start+p.delta,n,32]+owner
 a=[];cost=[];audit=[]
 for i,(k,v)in enumerate(bits):
    h,d=p.full[i][0].shape[1::2];hdr+=[h,d,k,v]
    for t,b in enumerate([k,v]):
        z=cols[i,t,b];a.append(z)
        meta=4*h*n*d//32;payload=h*n*d*b//8;prefix=2*h*d*p.s;tail=2*h*d*(p.N-n)
        assert len(z)==meta+payload+prefix+tail
        audit.append([i,t,prefix,payload,meta,tail])
    cost.append(sum(map(len,a[-2:])))
 head=struct.pack('<%di'%len(hdr),*hdr)
 return head+b''.join(a),cost,audit
def split(buf,rule,s,N,bits,delta,dev):
 L=len(rule['owner']);S=len(bits);n=N//32*32
 header=list(struct.unpack_from('<%di'%(9+L+4*S),buf))
 assert header[:9+L]==[120032,1,L,S,s,N,s+N+delta,n,32]+rule['owner']
 off=len(header)*4;out=[]
 for i,pair in enumerate(bits):
    h,d,k,v=header[9+L+i*4:13+L+i*4]
    assert [k,v]==pair and 4*h*d==rule['price'][i]and d%32==0
    arr=[]
    for t,b in enumerate(pair):
        size=(h*d*(s+N-n)*2)+(h*d*n*(b+1)//8)
        payload=memoryview(buf)[off:off+size];off+=size
        arr.append((H(payload),payload,h,d,b))
    out.append(arr)
 assert off==len(buf)
 return out
def uncol(payload,side,h,d,b,s,N,dev):
 n=N//32*32;pos=0
 def take(shape,dtype):
    nonlocal pos
    size=1
    for t in shape:size*=t
    length=size*torch.empty((),dtype=dtype).element_size()
    if not size:return torch.empty(shape,device=dev,dtype=dtype)
    z=torch.frombuffer(bytearray(payload[pos:pos+length]),dtype=dtype).view(*shape).to(dev)
    pos+=length
    return z
 pre=take((1,h,s,d),torch.bfloat16)
 c=take((1,h,n,d*b//32) if side else (1,h,n*b//32,d),torch.int32)
 dims=(1,h,n,d//32,1)if side else (1,h,n//32,1,d)
 sc=take(dims,torch.float16);mn=take(dims,torch.float16)
 tail=take((1,h,N-n,d),torch.bfloat16);assert pos==len(payload)
 vals=decode(c,sc,mn,b,side)
 assert torch.isfinite(vals).all()
 return torch.cat([pre,vals.bfloat16(),tail],2)
def test(dev):
 torch.manual_seed(6123012);res=[]
 for side in range(2):
  for b in [2,4]:
   for i in [0,1]:
    x=torch.randn(1,2,96,128,dtype=torch.bfloat16,device=dev)
    if i:x[0,0]=3.5
    c,s,m,r=encode(x,side,b,True)
    if i:assert (decode(c,s,m,b,side)[0,0]==3.5).all()
    res.append(r)
 return res
