"""Fixed-query convex four-code fit. All calibration uses twelve unlabeled documents.
Each text part is exactly collapsed to a single log-normalizer, never approximated by truncating the text."""
from pathlib import Path
import torch,sys,time,os,json
def system(base,ref,f,u):
    # base,ref H,R,N -- ref is a probability vector; f H,R,N,4.
    delta=torch.matmul(f.view(len(f),-1,4),u[:,:,None]).reshape_as(base)
    logits=base+delta
    logp=logits.log_softmax(-1)
    p=logp.exp()
    cost=-(ref*logp.nan_to_num(neginf=0.)).sum(-1).mean(-1)
    g=((p-ref)[:,:,:,None]*f).sum((1,2))/f.size(1)
    # center explicitly for stability under large offsets
    d=f-(p[:,:,:,None]*f).sum(2,keepdim=True)
    xt=d.view(len(d),-1,4).transpose(-1,-2)
    h=xt@((p[:,:,:,None]*d).view(len(d),-1,4))/f.size(1)
    return cost,g,h
def optimize(z,ref,f,initial,steps=16):
    u=initial.clone();u0=u.clone();trace=[];eye=torch.eye(4,device=z.device,dtype=z.dtype)
    def loss(v):
        a=z+((f.reshape(len(f),-1,4)@v[:,:,None]).reshape_as(z))
        return -(ref*a.log_softmax(-1).nan_to_num(neginf=0.)).sum(-1).mean(-1)
    pure=loss(0*initial);initial_score=loss(initial)
    # Initialize from the lower CE location, head by head; no transfer data.
    u=torch.where((pure<initial_score)[:,None],0*u,u)
    before=loss(u)
    for j in range(steps):
        cost,grad,H=system(z,ref,f,u)
        H=(H+H.transpose(-1,-2))/2
        damp=H.diagonal(dim1=-1,dim2=-2).mean(-1)*1.e-6+1.e-8
        delta=torch.linalg.solve(H+damp[:,None,None]*eye,grad.unsqueeze(-1)).squeeze(-1)
        assert torch.isfinite(delta).all()
        gd=(grad*delta).sum(-1)
        trace.append([cost.mean().item(),grad.norm(dim=-1).max().item(),gd.max().item()])
        if grad.norm(dim=-1).max()<1e-5 or gd.max()<1e-9:break
        # Armijo backtracking; compare with the original value even under floating-point rounding.
        step=torch.ones_like(gd);todo=gd>1.e-10;new=u.clone()
        for it in range(14):
            cand=u-step[:,None]*delta
            ok=(loss(cand)<=cost-1e-4*step*gd)&todo
            new[ok]=cand[ok];todo &= ~ok
            if not todo.any():break
            step=step*.5
        if torch.equal(u,new):break
        u=new
    final,g,H=system(z,ref,f,u)
    assert torch.isfinite(u).all() and (final<=before+2e-6).all()
    entropy=-(ref*ref.clamp_min(1.e-38).log()).sum(-1).mean(-1)
    log=dict(zero=(pure-entropy).tolist(),mean=(initial_score-entropy).tolist(),fit=(final-entropy).tolist(),
        grad=g.norm(dim=-1).tolist(),trace=trace)
    return u,log
def make_obs(q,K,s,e,scale):
    import posterior as post
    x=K[0,:,s:e];c,a,r=post.codes(x);S=K.size(2);h=x.size(0);L=min(4,q.size(2));ng=q.size(1)//h
    Q=q[0,:,-L:].reshape(h,ng*L,-1).float()*scale
    def dot(y):return Q@y.float().transpose(-1,-2)
    exact=dot(K[0]);exact[:,:,-L:]+=torch.full((L,L),-torch.inf,device=K.device).triu_(1).repeat(ng,1)
    text=torch.cat([exact[:,:,:s],exact[:,:,e:]],-1).logsumexp(-1,keepdim=True)
    base=torch.cat([dot(a+r*c.float()),text],-1)
    ref=torch.cat([exact[:,:,s:e],text],-1).softmax(-1)
    ff=torch.stack([dot(r*(c==i)) for i in range(4)],-1)
    ff=torch.nn.functional.pad(ff,(0,0,0,1))
    assert torch.isfinite(ff).all() and torch.isfinite(base).all()
    return (base.cpu(),ref.cpu(),ff.cpu()),post.stats(x,c,a,r)
class Observe:
    def __init__(self,net,cache,s,e):
        self.net=net;self.cache=cache;self.s=s;self.e=e;self.samples=[];self.stats=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        import adapters3 as ad
        K,V=self.cache[mod.layer_idx];K=torch.cat((K,k),2);V=torch.cat((V,v),2)
        m=ad.mask(self.net,len(q),q.size(2),K.size(2),q.size(2))
        data,mom=make_obs(q,K,self.s,self.e,kw['scaling'])
        self.samples.append(data);self.stats.append(mom)
        return ad.t.ORIG(mod,q,K,V,m,**kw)
def design(items,device):
    pad=max(x[0].size(-1) for x in items)
    def get(i):
        a=[]
        for it in items:
            d=(0,pad-it[0].size(-1));d=(0,0,*d) if i==2 else d
            a.append(torch.nn.functional.pad(it[i],d,value=-torch.inf if i==0 else 0))
        return torch.cat(a,1).to(device)
    return tuple(get(i) for i in range(3))
def calibrate(net,proc):
    import adapters3 as ad,posterior as post
    samples=[];mom=[];ids=[]
    for r in ad.iterate('cal',0,12):
        cache,s,e,pos,ts,*rest=ad.make(net,proc,r)
        ctl=Observe(net,cache,s,e)
        ad.forward(net,pos,ts,ctl)
        samples.append(ctl.samples);mom.append(torch.stack(ctl.stats))
        assert len(ctl.samples)==net.L
        ids.append(r['src'])
        del ctl,cache,rest
    tbl=post.table(torch.stack(mom).sum(0))
    log=[];coeff=[]
    for layer in range(net.L):
        a=design([s[layer] for s in samples],'cuda')
        sol,rec=optimize(*a,tbl[layer,:,:,0])
        coeff.append(sol);log.append(rec)
        del a
    return dict(mean=tbl,fit=torch.stack(coeff),logs=log,cal=ids)
def test():
    torch.manual_seed(20261228)
    dtype=torch.float64
    h,n,v=4,60,33
    f=torch.randn(h,n,v,4,dtype=dtype);u=torch.randn(h,4,dtype=dtype)
    z=torch.randn(h,n,v,dtype=dtype);z[:,0,-3:]=-torch.inf
    p=(z+(f*u[:,None,None,:]).sum(-1)).softmax(-1)
    x=torch.zeros_like(u,requires_grad=True)
    c,g,j=system(z,p,f,x);g0=torch.autograd.grad(c.sum(),x,create_graph=True)[0]
    h0=torch.stack([torch.autograd.grad(g0[:,i].sum(),x,retain_graph=True)[0] for i in range(4)],1)
    assert torch.allclose(g,g0,atol=1e-10) and torch.allclose(j,h0,atol=1e-10)
    sol,log=optimize(z,p,f,x.detach());error=(sol-u).abs().max().item()
    assert error<1.e-4
    print('grad',float((g-g0).detach().abs().max()),'H',float((j-h0).detach().abs().max()),'coef',error)
if __name__=='__main__':test()