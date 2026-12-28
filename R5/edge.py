"""Matched extreme-cell tests and normalized-vs-within mass KL decomposition. Diagnostics use two representations."""
from pathlib import Path
import sys,os,time,math,torch,json
import family6,posterior as post,adapters3 as ad
from adapters3 import write,sha,t,b,DT
methods=['plain','naive','protect','count','ls3','restore','damage','rotate']
metrics=['KL','partition','within','mass_signed','abs_mass','top','key_mse','readout']
def singleton(c):
    n=c.shape[1];z=torch.nn.functional.pad(c,(0,0,0,(-n)%128),value=255)
    v=z.reshape(z.size(0),-1,128,z.size(2))
    flag=lambda bit:(v==bit)&((v==bit).sum(2,keepdim=True)==1)
    return (flag(0)|flag(3)).reshape_as(z)[:,:n]
def relocate(x):
    _,n,d=x.shape
    ids=torch.arange(n,device=x.device);a=ids//128*128;l=(n-a).clamp_max(128)
    rot=a+(ids-a+l//2)%l
    return x.index_select(1,rot)
def observe(q,K,V,s,e,scale,verify):
    x=K[0,:,s:e]
    h=x.size(0);g=q.size(1)//h;L=min(q.size(2),4);dim=q.size(-1)
    zq=q[0,:,-L:].reshape(h,g*L,dim).float()*scale
    dot=lambda y:zq@y.float().transpose(-1,-2)
    orig=dot(K[0]);orig[:,:,-L:]+=torch.full((L,L),-torch.inf,device=x.device).triu_(1).repeat(g,1)
    text=torch.cat([orig[:,:,:s],orig[:,:,e:]],-1).logsumexp(-1,keepdim=True)
    exact=orig[:,:,s:e];mass0=exact.logsumexp(-1,keepdim=True)
    lp0=exact.log_softmax(-1);p0=lp0.exp();visual=mass0-text;alpha=visual.sigmoid()
    bern0=torch.cat([mass0,text],-1).log_softmax(-1)
    val=V[0].float()
    meanT=torch.cat([orig[:,:,:s],orig[:,:,e:]],-1).softmax(-1)@torch.cat([val[:,:s],val[:,e:]],1)
    meanV=p0@val[:,s:e]
    d0=alpha*(meanV-meanT)
    c,a,r=post.codes(x);one=singleton(c)
    raw=(a+r*c.float()).to(DT)
    naive=(a+r*(c.float()+.25*(c==0)-.25*(c==3))).to(DT)
    count=post.count_mean(c,a,r)
    ls=post.fitted(x,c,3)
    delta=(ls.float()-raw.float())*one
    d=relocate(delta)
    if verify:
        assert torch.equal(raw,b.expand(*b.codec(x,2,128,True)[:2],2,128,True))
        assert torch.allclose(d.square().mean(),delta.square().mean(),rtol=2e-5)
        assert torch.equal(count[one],raw[one])
    branches=[raw,naive,torch.where(one,raw,naive),count,ls,torch.where(one,raw,ls),torch.where(one,ls,raw),raw.float()+d]
    def eval1(y):
        alt=dot(y);mass1=alt.logsumexp(-1,keepdim=True)
        lp=alt.log_softmax(-1)
        bern=torch.cat([mass1,text],-1).log_softmax(-1)
        kl1=(bern0.exp()*(bern0-bern)).sum(-1)
        kl2=(p0*(lp0-lp)).sum(-1)*alpha[:,:,0]
        diff=bern[...,0:1].exp()-alpha
        rms=(bern[...,0:1].exp()*(lp.exp()@val[:,s:e]-meanT)-d0).square().sum(-1)
        change=(exact.argmax(-1)!=alt.argmax(-1)).float()
        if verify:
            y0=orig.clone();y0[:,:,s:e]=alt
            p=orig.log_softmax(-1).nan_to_num(neginf=0.)
            z=y0.log_softmax(-1).nan_to_num(neginf=0.)
            direct=(orig.softmax(-1)*(p-z)).sum(-1)
            assert (direct-kl1-kl2).abs().max()<.0002
            direct_mse=((orig.softmax(-1)-y0.softmax(-1))@val).square().sum(-1)
            assert torch.allclose(direct_mse,rms,atol=.005,rtol=.003)
        return torch.stack([(kl1+kl2).mean(),kl1.mean(),kl2.mean(),diff.mean(),diff.abs().mean(),change.mean(),
                      (x.float()-y.float()).square().mean(),rms.mean()])
    diagnostics=torch.stack([one.float().mean(),(c.eq(0)|c.eq(3)).float().mean(),delta.square().mean(),
           (ls.float()-raw.float()).square().mean(),alpha.mean(),(p0@one.float().mean(-1,keepdim=True)).mean()])
    return torch.stack([eval1(y) for y in branches]),diagnostics
class Probe:
    def __init__(self,net,cache,s,e,verify):self.cache=cache;self.s=s;self.e=e;self.net=net;self.verify=verify;self.samples=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        K,V=self.cache[mod.layer_idx];K=torch.cat((K,k),2);V=torch.cat((V,v),2)
        self.samples.append(observe(q,K,V,self.s,self.e,kw['scaling'],self.verify))
        mask=ad.mask(self.net,len(q),q.size(2),K.size(2),q.size(2))
        return t.ORIG(mod,q,K,V,mask,**kw)
@torch.inference_mode()
def main():
    job,name=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    net,proc=ad.load(name);assert net.name_r5!='pali'
    sets=['doc:27','text:24','info:24','chart:32']
    write(d/'env.json',dict(**ad.identity(net),script=sha(__file__),post=sha(post.__file__),argv=sys.argv,sets=sets,
        estimators=methods,metrics=metrics,other=['fraction','edges','energy_s','energy','mass','att_fraction']))
    st=time.time();i=0
    for group in sets:
        tag,n=group.split(':')
        for r in ad.iterate(tag,0,int(n)):
            cache,s,e,pos,ts,native,f=ad.make(net,proc,r)
            ctl=Probe(net,cache,s,e,r['idx']==0)
            z=ad.forward(net,pos,ts,ctl)
            if not r['idx']:assert torch.equal(z,ad.forward(net,pos,ts,ad.Control(net,cache,ts.size(1))))
            m,aux=map(torch.stack,zip(*ctl.samples))
            assert torch.isfinite(m).all() and torch.isfinite(aux).all()
            write(d/f'i{i:04d}.json',dict(qid=r['qid'],src=r['src'],set=tag,index=r['idx'],N=e-s,m=m.tolist(),aux=aux.tolist()))
            i+=1;print(i,tag,round(time.time()-st,2),flush=True)
            del cache,ctl,f
    print('completed',i)
if __name__=='__main__':main()