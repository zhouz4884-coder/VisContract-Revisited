"""Read-only local Taylor test. The measurement keeps K and q errors isolated.
No validation image or text contributes to the lookup tables."""
from pathlib import Path
import math,hashlib,json,time,os,sys,torch
import family6,adapters3 as ad
from adapters3 import b,sha,write,t,DT
def codes(x):
    # (KVH,N,D) with post-RoPE keys, actual unrounded source and FP16 grid metadata
    kc,meta,c=b.codec(x,2,128,True)
    assert torch.equal(c,b.unpack_codes(kc,2))
    z=meta.index_select(1,torch.arange(c.size(1),device=c.device)//128).float()
    a,s=z.unbind(-1)
    return c,a,s
def stats(x,c,a,s):
    e=x.float()-a-c.float()*s
    return torch.stack([torch.stack([(val*(c==i)).sum((1,2)) for val in [s.square(),s*e,e.square()]],-1)
                        for i in range(4)],1).double()
def table(cumulative):
    ss,se,ee=cumulative.unbind(-1)
    u=se/ss.clamp_min(1e-15)
    v=(ee-2*u*se+u.square()*ss).clamp_min(0)/ss.clamp_min(1e-15)
    return torch.stack([u,v],-1).float()
def decode(c,a,s,tbl):
    idx=c.reshape(c.size(0),-1).long()
    arg=tbl.gather(1,idx[...,None].expand(-1,-1,2)).reshape(*c.shape,2)
    return (a+s*(c.float()+arg[...,0])).to(DT),s.square()*arg[...,1]
def count_mean(c,a,step):
    h,n,d=c.shape;pad=(-n)%128
    x=torch.nn.functional.pad(c,(0,0,0,pad),value=255).view(h,-1,128,d)
    z=x.float()
    for bit,side in [(0,1),(3,-1)]:
        mask=x==bit;count=mask.sum(2,keepdim=True)
        z=z+side*.25*mask*(1-1/count.clamp_min(1).float())
    return (a+step*z.reshape(h,-1,d)[:,:n]).to(DT)
def fitted(x,c,steps=0):
    # One affine fit per group given its labels. Then optional alternating exact nearest-bin and LS steps.
    # No duplicate pseudo-samples near the short block, no outside codebook.
    h,n,d=x.shape;ng=math.ceil(n/128);pad=128*ng-n
    def prep(y):
        return torch.nn.functional.pad(y.float(),(0,0,0,pad)).view(h,ng,128,d)
    weights=(torch.arange(ng*128,device=x.device)<n).float().view(1,ng,128,1)
    ct=weights.sum(2,keepdim=True)
    y=prep(x);mu=y.sum(2,keepdim=True)/ct;z=prep(c)
    for it in range(steps+1):
        code=z.sum(2,keepdim=True)/ct
        t=z-code
        slope=(t*(y-mu)*weights).sum(2,keepdim=True)/(t.square()*weights).sum(2,keepdim=True).clamp_min(1e-12)
        slope=slope.clamp_min(0)
        center=mu-code*slope
        if it<steps:
            z=((y-center)/slope.clamp_min(1e-12)).round().clamp(0,3)*weights
    return (center.half().float()+slope.half().float()*z).view(h,ng*128,d)[:,:n].to(DT)
def collect(net,proc):
    cumulative=None;src=[]
    for r in ad.iterate('cal',0,12):
        cache,s,e,*_=ad.make(net,proc,r);src.append(r['src'])
        samples=[]
        for key,_ in cache:
            x=key[0,:,s:e]
            samples.append(stats(x,*codes(x)))
        m=torch.stack(samples)
        if cumulative is None:cumulative=m
        else:cumulative+=m
        del cache
    tab=table(cumulative)
    assert tab.shape==(net.L,net.config.text_config.num_key_value_heads,4,2) and torch.isfinite(tab).all()
    return tab,src
methods=['plain','mean','plus','minus','taylor','opposite','fit','ls3','uniform_minus','bias_only','minmax_count']
metrics=['kl','tv','top','mass','mass_abs','v_mse','meanerr','varerr','var_est','group_err','group_est','resid3','ls_mse']
def measure(mod,q,k,v,kw,cache,s,e,tbl):
    K0,V0=cache[mod.layer_idx];K=torch.cat((K0,k),2);V=torch.cat((V0,v),2)
    # Last 4 query positions. Strictly causal even under the native language mask.
    h=K.size(1);g=q.size(1)//h;dim=q.size(-1);L=min(4,q.size(2));S=K.size(2)
    Q=q[0,:,-L:].float().reshape(h,g*L,dim)*kw['scaling']
    def dot(x):return Q@x.float().transpose(-1,-2)
    z=dot(K[0])
    tri=torch.full((L,L),-torch.inf,device=z.device).triu_(1)
    z[:,:,-L:]+=tri.repeat(g,1)
    ref=z.softmax(-1);px=ref[:,:,s:e];Vs=V[0].float()
    y=ref@Vs
    raw=K[0,:,s:e]
    c,a,step=codes(raw)
    recon=(a+step*c.float()).to(DT)
    mean,var=decode(c,a,step,tbl)
    w=Q.square()
    var_est=w@var.transpose(-1,-2)
    unif=w@step.square().transpose(-1,-2)/12
    zraw=dot(recon);zmu=dot(mean)
    logref=z.log_softmax(-1).nan_to_num(neginf=0.)
    def sw(new):
        z2=z.clone();z2[:,:,s:e]=new;return z2
    p0=sw(zmu).softmax(-1)[:,:,s:e]
    corr=(.5-p0)*var_est
    zz=z[:,:,s:e];err=zz-zmu
    # If the conditional mean is correct, predicted logit variance should match its second moment.
    aux=[err.mean(),err.square().mean(),var_est.mean(),(err*p0).sum(-1).square().mean(),
            (var_est*p0.square()).sum(-1).mean(),err.abs().pow(3).mean()]
    def compare(pred):
        lr=sw(pred).log_softmax(-1);pr=lr.exp()
        delta=pr-ref;mass=delta[:,:,s:e].sum(-1)
        kl=(ref*(logref-lr.nan_to_num(neginf=0.))).sum(-1).mean()
        tv=delta.abs().sum(-1).mean()/2
        top=pr.argmax(-1).ne(ref.argmax(-1)).float().mean()
        readout=(delta@Vs).square().sum(-1).mean()
        return torch.stack([kl,tv,top,mass.mean(),mass.abs().mean(),readout])
    fit=fitted(raw,c);ls=fitted(raw,c,3)
    series=[zraw,zmu,zmu+.5*var_est,zmu-.5*var_est,zmu+corr,zmu-corr,dot(fit),dot(ls),zraw-.5*unif,
          zmu+((.5-p0.sum(-1,keepdim=True))*(var_est*p0).sum(-1,keepdim=True)/p0.sum(-1,keepdim=True).clamp_min(1e-15)),dot(count_mean(c,a,step))]
    assert len(series)==len(methods)
    out=torch.stack([compare(y)for y in series])
    err_k=torch.stack([(x.float()-raw.float()).square().mean()for x in (recon,mean,fit,ls)])
    return out,torch.stack(aux),err_k
class Audit:
    def __init__(self,net,c,s,e,tbl):self.net=net;self.cache=c;self.s=s;self.e=e;self.table=tbl;self.items=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        self.items.append(measure(mod,q,k,v,kw,self.cache,self.s,self.e,self.table[mod.layer_idx]))
        K,V=self.cache[mod.layer_idx];K=torch.cat((K,k),2);V=torch.cat((V,v),2)
        m=ad.mask(self.net,len(q),q.size(2),K.size(2),q.size(2))
        return t.ORIG(mod,q,K,V,m,**kw)
@torch.inference_mode()
def main():
    job,name=sys.argv[1:3];dest=Path(job);dest.mkdir(exist_ok=False);net,proc=ad.load(name)
    assert name!='pali'
    st=time.time();tbl,cal=collect(net,proc);sets=os.getenv('R5_POST','doc:27,text:24,info:24,chart:32').split(',')
    write(dest/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),sets=sets,cal=cal,table=tbl.tolist(),bytes=tbl.numel()*tbl.element_size(),
          metrics=metrics[:6],estimators=methods,diagnostics=metrics[6:-1],raw_mse=['plain','mean','fit','ls3']))
    print('calibrated',round(time.time()-st,1));j=0
    for item in sets:
        label,n=item.split(':')
        for r in ad.iterate(label,0,int(n)):
            assert r['src'] not in cal
            cache,s,e,pos,ts,native,values=ad.make(net,proc,r)
            ctl=Audit(net,cache,s,e,tbl)
            z=ad.forward(net,pos,ts,ctl)
            if r['idx']==0:assert torch.equal(z,ad.forward(net,pos,ts,ad.Control(net,cache,ts.size(1))))
            assert len(ctl.items)==net.L
            m,d,x=map(torch.stack,zip(*ctl.items))
            assert all(torch.isfinite(v).all()for v in (m,d,x))
            write(dest/f'i{j:04d}.json',dict(src=r['src'],qid=r['qid'],set=label,ordinal=r['idx'],N=e-s,m=m.tolist(),d=d.tolist(),x=x.tolist()))
            del ctl,cache,values
            j+=1;print(j,label,round(time.time()-st,2),flush=True)
    print('completed',j)
if __name__=='__main__':main()