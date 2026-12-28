"""Fit the same 2-bit affine format at write time. No calibration answers, dictionaries, offsets, or additional parameters in the runtime."""
import sys,os,json,math,time,struct,hashlib,io,zipfile
from pathlib import Path
import torch
sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[2]/'旧课题再选题'/'机会验证'))
import bank as b,layerbank as lb,v2_probe as a
from bank import DT,write,sha
def fit(x,key):
    z0,m0,c0=b.codec(x,2,128,key)
    # shape [H,groups,D,128] in key or [H,N,1,128] in value.
    h,n,w=x.shape
    if key:
        X=torch.nn.functional.pad(x.transpose(1,2).float(),(0,(-n)%128)).reshape(h,w,-1,128).transpose(1,2).contiguous()
        C=torch.nn.functional.pad(c0.transpose(1,2),(0,(-n)%128)).reshape(h,w,-1,128).transpose(1,2).contiguous()
        wt=(torch.arange(X.size(1)*128,device=x.device)<n).reshape(1,-1,1,128).float()
    else:
        X=x.float().unsqueeze(-2);C=c0.unsqueeze(-2);wt=X.new_ones(1,1,1,128)
    count=wt.sum(-1)
    mu=(X*wt).sum(-1)/count
    def real(m,c):return (m[...,0,None].float()+c.float()*m[...,1,None].float()).to(DT).float()
    best=((X-real(m0,C)).square()*wt).sum(-1)
    init=best.sum()
    mc=m0;cc=C
    std=(((X-mu[...,None]).square()*wt).sum(-1)/count).sqrt()
    for radius in (0.,1.5):
        if radius==0:
            u=m0[...,0].float();v=m0[...,1].float()
        else:
            u=mu-std*radius;v=std*(2*radius/3)
        for step in range(5):
            # Assignment and acceptance computed with the scale/bias as actually serialized.
            u=u.half().float();v=v.half().float()
            q=((X-u[...,None])/v.clamp_min(1e-12)[...,None]).round().clamp_(0,3)
            cand=torch.stack((u,v),-1).half()
            er=((X-real(cand,q)).square()*wt).sum(-1)
            ok=(er<best)&torch.isfinite(er)&(v>0)
            best=torch.where(ok,er,best);mc=torch.where(ok[...,None],cand,mc);cc=torch.where(ok[...,None],q.byte(),cc)
            if step!=4:
                mq=(q*wt).sum(-1)/count;z=q-mq[...,None];den=(z.square()*wt).sum(-1)
                slope=(z*X*wt).sum(-1)/den.clamp_min(1e-12)
                v=torch.where(den>.001,slope.clamp_min(0),v)
                u=torch.where(den>.001,mu-v*mq,u)
    if key:c=cc.transpose(1,2).flatten(-2)[...,:n].transpose(1,2)
    else:c=cc.squeeze(-2)
    z=b.pack_codes(c,2)
    assert z.shape==z0.shape and mc.shape==m0.shape
    return (z0,m0),(z,mc),torch.stack((init,best.sum(),(best==0).float().sum(),X.new_tensor(float(best.numel()))))
def check(x,ab,key):
    def err(code):
        z,m=code
        y=b.expand(z,m,2,128,key).float()
        e=(y-x.float()).square()
        if not key:return e.sum(-1)
        return torch.nn.functional.pad(e.transpose(1,2),(0,(-x.shape[1])%128)).unflatten(-1,(-1,128)).sum(-1)
    u=err(ab[0]);v=err(ab[1]);assert (v<=u+1e-6).all() and torch.isfinite(v).all()
def selftest():
    g=torch.Generator().manual_seed(77)
    for n in (17,128,129,374,512):
        x=torch.randn((4,n,128),generator=g).to(DT)
        x[0]=1
        for key in (True,False):
            a,c,s=fit(x,key);check(x,(a,c),key)
            assert abs(float(s[0]-s[1]))>0.
def wpage(folder,j,cache,order,s,e,pos,styles,orig=None):
    n=e-s;ns=lb.goal(n)
    head=struct.pack('<36i',781337,2,n,s+1,pos,2,128,28,*ns)
    outside=b''.join(lb.raw(torch.cat((x[0,:,:s],x[0,:,e:]),1)) for p in cache for x in p)
    bank=bytearray(head+outside);parts=[];stats=[]
    for i,m in enumerate(ns):
        for side,x0 in enumerate(cache[i]):
            x=x0[0,:,s:e]
            if m!=n:x=x.index_select(1,order[:m].sort().values)
            a,c,perf=fit(x,side==0)
            if j==0:check(x,[a,c],side==0)
            stats.append(perf)
            parts.append([lb.raw(z)+lb.raw(meta) for z,meta in (a,c)])
    sizes={};base=hashlib.sha256(bank)
    for part in parts:base.update(part[0])
    if orig:
        assert sha(orig)==base.hexdigest(),(orig,base.hexdigest(),sha(orig))
    for st in styles:
        path=folder/f'{j:03d}_{st}.lkv'
        h=hashlib.sha256()
        with path.open('xb') as fd:
            fd.write(bank);h.update(bank)
            for i,opts in enumerate(parts):
                data=opts[int(st=='fit' or (i%2==0 and st=='fitK') or (i%2==1 and st=='fitV'))]
                fd.write(data);h.update(data)
        sizes[st]=dict(sha=h.hexdigest(),bytes=path.stat().st_size)
    assert len(set(v['bytes'] for v in sizes.values()))==1
    return dict(N=n,S=s+1,reference_sha=base.hexdigest(),sizes=sizes,raw_bytes=2048*28*(e+1),
              SSE=torch.stack(stats).reshape(28,2,4).tolist())
@torch.inference_mode()
def main():
    name,src,ref,styles,num=sys.argv[1:6]
    d=Path(name);d.mkdir(exist_ok=False);st=time.time()
    write(d/'env.json',dict(**b.env(),builder=sha(__file__),argv=sys.argv,bundle=sha(src)))
    net,proc=b.model();print('loaded',time.time()-st)
    with zipfile.ZipFile(src) as f:
        rows=json.loads(f.read('index.json'))[:int(num)]
        for j,item in enumerate(rows):
            x=f.read(item['id']+'.jpg');assert hashlib.sha256(x).hexdigest()==item['sha']
            im=b.Image.open(io.BytesIO(x)).convert('RGB')
            cache,s,e,pos=b.prefix(net,proc,im);n=e-s
            xf,valid,_=a.feats(cache,s,e,torch.float32)
            order=a.block(xf,valid,[math.ceil(n/16)])
            info=wpage(d,j,cache,order,s,e,pos,styles.split(','),None if ref=='-' else Path(ref)/f'{j:03d}_twelve.lkv')
            info.update(id=item['id'],img=item['sha'])
            write(d/f'{j:03d}.json',info)
            del cache,xf,order
            print(j+1,round(time.time()-st,1))
    print('completed',len(rows))
if __name__=='__main__':main()
