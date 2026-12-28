"""Choose between nearest and stochastic 2-bit V rounding only in the writer.
Call on one layer at a time. No extra fields. No answer-time randomization.
"""
import torch
from balance_v import effective_values, objective

@torch.no_grad()
def round_v(x,u,m,*,seed,gamma=1./16,mode="gate"):
    """Input [KV-head,N,128], uint8 original codes, half lo/step [H,N,G,2].
    mode 'nearest' leaves original codes unchanged even at ties.
    mode 'random' is an unconditional within-grid randomized rounding control.
    mode 'gate' uses the mean-error objective once for the entire layer.
    """
    assert x.ndim==3 and u.shape==x.shape and u.dtype==torch.uint8
    assert m.dtype==torch.float16 and m.shape[:2]==x.shape[:2] and m.shape[-1]==2
    assert mode in ("nearest","random","gate") and 0.<gamma<=1.
    if mode=="nearest":return u.clone()
    gen=torch.Generator(device=x.device).manual_seed(int(seed))
    groups=m.size(2)
    a=x.float().unflatten(-1,(groups,x.size(-1)//groups))
    lo,step=m.float().unbind(-1)
    pos=((a-lo[...,None])/step[...,None].clamp_min(1.e-9)).clamp_(0,3).flatten(-2)
    r=torch.rand(pos.shape,generator=gen,device=pos.device,dtype=torch.float32)
    candidate=(pos+r).floor_().clamp_(0,3).byte()
    candidate=torch.where((step>0).unsqueeze(-1).expand_as(a).flatten(-2),candidate,u)
    if mode=="random":return candidate.contiguous()
    def cost(z):
        return objective(effective_values(z,m)-x.float(),gamma).mean()
    return torch.where(cost(candidate)<cost(u),candidate,u).contiguous()

