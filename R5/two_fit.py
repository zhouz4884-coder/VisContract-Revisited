"""Box-constrained convex softmax calibration, two dimensions, no labels."""
import torch
def objective(z,features,p,w,theta):
    dist=z+features[:,:,0]*theta[0]+features[:,:,1]*theta[1]
    log=dist.log_softmax(-1);q=log.exp()
    f=-(w*(p*log).sum(-1)).sum()
    g=(((q-p)*w[:,None])[:,:,None]*features).sum((0,1))
    d=features-(features*q[:,:,None]).sum(1,keepdim=True)
    M=(q*w[:,None])
    h=torch.stack([(d[:,:,i]*d[:,:,j]*M).sum() for i in range(2)for j in range(2)]).reshape(2,2)
    gap=torch.maximum(g*theta,g*(theta-1)).sum()
    return f,g,h,gap
def solve(z,x,p,w,limit=28):
    # Use fp64 throughout the two-variable optimization for the certificate.
    z,x,p,w=[v.double() for v in (z,x,p,w)]
    p=p/p.sum(-1,keepdim=True);w=w/w.sum()
    entropy=-(w*(p*p.clamp_min(1e-200).log()).sum(-1)).sum()
    theta=z.new_tensor([0.,0.]);trace=[]
    def value(q):
        log=(z+x[:,:,0]*q[0]+x[:,:,1]*q[1]).log_softmax(-1)
        return -(w*(p*log).sum(-1)).sum()
    for _ in range(limit):
        f,g,h,gap=objective(z,x,p,w,theta)
        trace.append(dict(theta=theta.tolist(),kl=float(f-entropy),gradient=g.tolist(),gap=float(gap)))
        if gap<1e-9:break
        h=h+torch.eye(2,device=h.device,dtype=h.dtype)*(h.trace()*1e-8+1e-11)
        # Exact minimizer of a damped quadratic over a two-dimensional box.
        candidates=[theta]
        u=theta-torch.linalg.solve(h,g)
        if bool(((u>=0)&(u<=1)).all()):candidates.append(u)
        for k in range(2):
            for b in (0.,1.):
                v=theta.clone();v[k]=b
                v[1-k]=(theta[1-k]-(g[1-k]+h[1-k,k]*(b-theta[k]))/h[1-k,1-k]).clamp(0,1)
                candidates.append(v)
        delta=torch.stack(candidates)-theta
        best=delta[(delta@g+.5*((delta@h)*delta).sum(-1)).argmin()]
        slope=best@g
        step=1.
        for _ in range(20):
            cand=(theta+step*best).clamp(0,1)
            if value(cand)<=f+1e-4*step*slope:break
            step*=.5
        else:break
        if torch.equal(theta,cand):break
        theta=cand
    f,g,h,gap=objective(z,x,p,w,theta)
    assert torch.isfinite(theta).all() and torch.isfinite(gap)
    return theta.float().tolist(),dict(kl=float(f-entropy),gap=float(gap),trace=trace)
def selftest():
    torch.manual_seed(77)
    z=torch.randn(11,59,dtype=torch.float64);x=torch.randn(11,59,2,dtype=z.dtype)
    w=torch.ones(11,dtype=z.dtype)/11
    for val in ([.3,.7],[0.,0.],[1.,1.],[.7,-.4],[-1.2,1.4]):
        p=(z+x@z.new_tensor(val)).softmax(-1)
        t,r=solve(z,x,p,w)
        if all(0<=v<=1 for v in val):assert torch.allclose(torch.tensor(t),torch.tensor(val),atol=1e-6)
        assert r['gap']<1e-7
        print(val,t,r['gap'])
if __name__=='__main__':selftest()