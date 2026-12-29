"""R9. Pure tensor arithmetic for conditional read replacement at native post-RoPE queries."""
import torch
import math
import hashlib
import json


def signature(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def dot(q,k,scale):
    # q=(batch, query heads, T, d). Repeated query heads are contiguous within each GQA group.
    b,h,t,d=q.shape
    g=k.size(1)
    assert h%g==0 and k.size(-1)==d
    return ((q.float().reshape(b,g,h//g*t,d) @ k.float().transpose(-2,-1))*scale).reshape(b,h,t,k.size(2))


def product(w,v):
    b,h,t,n=w.shape
    g=v.size(1)
    assert v.size(2)==n and h%g==0
    return (w.reshape(b,g,h//g*t,n) @ v.float()).reshape(b,h,t,v.size(-1))


def visual(q,K,V,mask,scale):
    z=dot(q,K,scale)
    if mask is not None:
        z=z+mask.float()
    return product(z.softmax(-1),V)


def partition(q,K,V,mask,s,e,scale):
    """Only image columns [s,e) are visual; keep exact recipient text mask and other positions."""
    z=dot(q,K,scale)+mask.float()
    a=z[...,s:e]
    other=torch.cat((z[...,:s],z[...,e:]),-1)
    tv=torch.cat((V[:,:,:s],V[:,:,e:]),2)
    m=product(a.softmax(-1),V[:,:,s:e])
    t=product(other.softmax(-1),tv)
    alpha=(a.logsumexp(-1,keepdim=True)-other.logsumexp(-1,keepdim=True)).sigmoid()
    return alpha,t,m


def combine(alpha,t,m):
    return t+alpha*(m-t)


def kl(ref,z):
    # Full vocabulary, no top-k. Compute log probabilities in FP32 and reductions in FP64.
    lp=ref.float().log_softmax(-1)
    other=z.float().log_softmax(-1)
    return (lp.exp()*(lp-other)).sum(-1,dtype=torch.float64)


def four(ref,z):
    """Order 00/10/01/11. Form z+ before any averaging. Preserve tiny signed round-off."""
    assert z.size(0)==4 and z.ndim==2 and ref.ndim==1
    add=z[1].float()+z[2].float()-z[0].float()
    a,b,c,d,p=kl(ref,torch.cat([z.float(),add[None]],0)).tolist()
    g0=b-a
    g1=d-c
    interaction=g1-g0
    geom=p-b-c+a
    remainder=d-p
    err=abs(interaction-geom-remainder)
    assert err<1.e-8 and all(math.isfinite(x)for x in (a,b,c,d,p))
    return dict(loss=[a,b,c,d],add=p,g0=g0,g1=g1,gamma=interaction,G_KL=geom,R=remainder,
                identity_error=err,additive_g1=g0+geom)


def norm2(x):
    return x.float().square().sum(-1).mean()


def decompose(cc,fc,cf,ff):
    """First letter selects q, second selects S. Residuals are per-head vectors."""
    def item(d,r):
        error=cc-ff
        T,D,Q=map(norm2,(error,d,r))
        cross=2*(d*r).sum(-1).mean()
        err=(T-D-Q-cross).abs()
        assert float(err)<max(2.e-5,1.e-5*float(T+D+Q))
        return dict(T=float(T),D=float(D),Q=float(Q),twice_inner=float(cross),error=float(err),
                    head_T=error.square().sum(-1).flatten().tolist(),
                    head_D=d.square().sum(-1).flatten().tolist(),
                    head_Q=r.square().sum(-1).flatten().tolist(),
                    head_twice_inner=(2*(d*r).sum(-1)).flatten().tolist())
    return dict(forward=item(fc-ff,cc-fc),reverse=item(cc-cf,cf-ff))


def norm_match(vector,reference):
    size=reference.float().norm(dim=-1,keepdim=True)
    current=vector.float().norm(dim=-1,keepdim=True)
    return torch.where(current>0,vector.float()*(size/current.clamp_min(1.e-20)),torch.zeros_like(vector.float()))


def wrong_query(q,donor):
    # Fixed signed coordinate permutation within each actual Q head. Norm matched in FP32.
    delta=donor.float()-q.float()
    alt=torch.roll(delta,delta.size(-1)//2+1,-1)
    return q.float()+norm_match(alt,delta)


def masked_positions(start,padding,history,length):
    p=torch.arange(length,device=padding.device)
    return (p[None]+history-padding[:,None]).clamp_min(0)+start


def finite_array(x):
    if not bool(torch.isfinite(x).all()):
        raise FloatingPointError("Nonfinite diagnostic")
    return x.detach().cpu().tolist()

