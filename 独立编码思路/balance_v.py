"""Writer-only 2-bit V code adjustment. No model calls. Source input [H,N,D].
Use after any affine fit, before pack_codes. Meta shape [H,N,D/g,2] as in bank.py.
"""
import torch

def effective_values(u,m):
    # Match bank.expand: half metadata -> FP32 arithmetic -> BF16 cache.
    ng=m.shape[-2]
    z=u.float().unflatten(-1,(ng,u.shape[-1]//ng))
    a=m.float()
    return (a[...,0,None]+z*a[...,1,None]).flatten(-2).to(torch.bfloat16).float()

def objective(e,gamma):
    # [H,N,D] -> [H,D]. Accumulate in FP32.
    return gamma*e.square().mean(1)+(1.-gamma)*e.mean(1).square()

@torch.no_grad()
def balance_v(x,u,m,gamma=1./16):
    """Balance the common per-channel value error across stored rows.
    x [kv_heads, n, head_dim], code u uint8, m [heads,n,groups,2] FP16.
    Returns new uint8 codes only. No additional inference inputs.
    """
    assert x.ndim==3 and u.shape==x.shape and u.dtype==torch.uint8
    assert m.dtype==torch.float16 and m.shape[:2]==x.shape[:2] and m.shape[-1]==2
    assert 0.<gamma<=1.
    n=x.shape[1]
    if n<2 or gamma==1.:return u.clone()
    original=effective_values(u,m)
    e=original-x.float()
    mean=e.mean(1,keepdim=True)
    trial=(u.short()-mean.sign().short()).clamp(0,3).byte()
    change=effective_values(trial,m)-original
    delta=change*(2*e+change)
    # Sorting by cost per unit common-error reduction is a proposal only.
    # The best prefix is chosen using the exact decoded-value objective.
    key=torch.where(change!=0,delta/change.abs().clamp_min(1.e-30),torch.inf)
    order=key.argsort(dim=1,stable=True)
    ds=change.gather(1,order).cumsum(1)
    dt=delta.gather(1,order).cumsum(1)
    diff=gamma*dt+(1.-gamma)*ds*(2*mean+ds/n)
    best=diff.argmin(1,keepdim=True)
    choose=torch.arange(n,device=u.device)[None,:,None]<=best
    use=torch.zeros_like(choose).scatter_(1,order,choose)
    candidate=torch.where(use,trial,u)
    final=effective_values(candidate,m)-x.float()
    keep=objective(final,gamma)<objective(e,gamma)
    return torch.where(keep[:,None,:],candidate,u).contiguous()

