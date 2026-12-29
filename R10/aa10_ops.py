"""A1/A2 local read interventions. Inputs are the actual post-norm/RoPE query, K and V.
This module has no filesystem, dataset or model loading code.
"""
import torch
NAMES="native0 native1 direct0 direct1 split00 split10 split01 split11 shift00 shift10 shift01 shift11".split()
OLD="full old end mass shape joint no_op cc00 cc10 cc01 cc11 at4 at9 att4 att9 old_copy full_copy".split()
# Two bits are always (partition, within-image). First four rows are controls.
MASS=(0,1,0,1,0,1,0,1,0,1,0,1)
SHAPE=(0,1,0,1,0,0,1,1,0,0,1,1)
PAIRS=((0,2),(1,3),(2,4),(3,7),(2,8),(3,11),(4,8),(5,9),(6,10),(7,11))
OLD_PAIRS=((1,6),(1,7),(2,5),(2,10),(5,10),(1,15),(0,16))
ATOL=1e-5
RTOL=1e-4


def combine_mask(b,qtime,kt,suffix_mask,dev,dtype):
    """R8 packet positions are [unquantized prefix, image], followed by left-padded text."""
    assert kt>=qtime and suffix_mask.ndim==2 and suffix_mask.size(0)==b
    m=torch.zeros(b,1,qtime,kt,device=dev,dtype=dtype)
    m[:,:,:,:suffix_mask.size(1)]=suffix_mask[:,None,None,:]
    if qtime>1:
        m[:,:,:,-qtime:]+=torch.full((qtime,qtime),-torch.inf,device=dev,dtype=dtype).triu_(1)
    return m


def _group(q,k):
    b,H,t,d=q.shape
    h=k.size(1)
    assert k.ndim==4 and k.size(0)==b and k.size(3)==d and H%h==0
    return q.reshape(b,h,H*t//h,d)


def _mul(z,v):
    b,H,t,_=z.shape
    h=v.size(1)
    return (z.reshape(b,h,H*t//h,-1)@v).reshape(b,H,t,-1)


def scores(q,k,scale,mask=None,softcap=None):
    b,H,t,d=q.shape
    r=(_group(q,k)@k.transpose(-1,-2)).reshape(b,H,t,-1)*scale
    if softcap:
        r=(r/softcap).tanh()*softcap
    if mask is None:return r
    if mask.dtype==torch.bool:return r.masked_fill(~mask,-torch.inf)
    return r+mask.to(r.dtype)


def _part(z,v):
    A=z.logsumexp(-1,keepdim=True)
    finite=torch.isfinite(A)
    probs=torch.where(finite,z,0.).softmax(-1).masked_fill(~finite,0.)
    return A,_mul(probs,v)


def four(q,kj,ki,v,mask,s,e,scale,softcap=None,*,dtype=torch.float32):
    """Full FP32 eager control, explicit mixture and independent joint-softmax shift.
    No self/endpoint bypass; ki and kj contain the complete text and visual rows.
    Returns [B,H,T,D] tensors, with identical logits masks on both reads.
    """
    assert 0<s<e<=kj.size(2) and kj.shape==ki.shape==v.shape
    q=q.to(dtype);v=v.to(dtype)
    z=scores(q,kj.to(dtype),scale,mask,softcap)
    alt=scores(q,ki.to(dtype),scale,mask,softcap)
    direct=_mul(z.softmax(-1),v)
    im=z[:,:,:,s:e]
    txt=torch.cat([z[:,:,:,:s],z[:,:,:,e:]],-1)
    tv=torch.cat([v[:,:,:s],v[:,:,e:]],2)
    A,m=_part(im,v[:,:,s:e])
    T,t=_part(txt,tv)
    B=alt[:,:,:,s:e].logsumexp(-1,keepdim=True)
    good=torch.isfinite(A)&torch.isfinite(B)
    # Empty visual partitions contribute only text. Empty text contributes only image.
    a=torch.where(good,torch.sigmoid(B-T),0.)
    split=a*m+(1.-a)*t
    # Independent joint softmax. Score shift is applied after softcap. No masked entry is revived.
    offset=torch.where(good,B-A,0.)
    mixed=torch.cat([z[:,:,:,:s],im+offset,z[:,:,:,e:]],-1)
    shift=_mul(mixed.softmax(-1),v)
    return direct,split,shift,(A.squeeze(-1),B.squeeze(-1),T.squeeze(-1),a.squeeze(-1))


def reference(q,kj,ki,v,mask,s,e,scale,softcap=None):
    """Independent high-precision head-expanded oracle for captured queries. Use short T."""
    factor=q.size(1)//kj.size(1)
    assert factor*kj.size(1)==q.size(1)
    q=q.double()
    def expand(t):
        return t.double().repeat_interleave(factor,dim=1)
    def score(key):
        y=torch.einsum('bhtd,bhnd->bhtn',q,expand(key))*scale
        if softcap:y=softcap*torch.tanh(y/softcap)
        if mask is None:return y
        return y.masked_fill(~mask,-torch.inf)if mask.dtype==torch.bool else y+mask.double()
    a,b=score(ki),score(kj)
    A=torch.logsumexp(a[...,s:e],-1,keepdim=True)
    B=torch.logsumexp(b[...,s:e],-1,keepdim=True)
    shifted=b.clone()
    shifted[...,s:e]=b[...,s:e]+torch.where(torch.isfinite(A)&torch.isfinite(B),A-B,0.)
    return torch.einsum('bhtn,bhnd->bhtd',shifted.softmax(-1),expand(v))


def legacy(y,q,k,v,ls,ip,s,scale,padmask,layer,gs,single):
    """Faithful reproduction of the two historical 17-row operations and their order."""
    B,H,T,D=q.shape
    h=k.size(1)
    assert B==17 and H%h==0 and h==(1 if single else 2)
    rk=(B,H*T,D)if single else (B,h,H*T//h,D)
    x=q.float().reshape(rk)*scale
    k0,v0=ls;k1,v1=ip
    def visual(key):
        left=key[0,:,s:]if single else key[:,:,s:]
        val=v0[0,:,s:]if single else v0[:,:,s:]
        zz=x@left.transpose(-2,-1).float()
        return zz.softmax(-1)@val.float(),zz.logsumexp(-1,keepdim=True)
    m0,l0=visual(k0)
    m1,l1=visual(k1)
    K=torch.cat((k0[:,:,:s].expand(B,-1,-1,-1),k),2)
    V=torch.cat((v0[:,:,:s].expand(B,-1,-1,-1),v),2)
    K=(K[:,0]if single else K).float()
    V=(V[:,0]if single else V).float()
    tx=(x@K.transpose(-1,-2)).view(B,H,T,-1)
    if T>1:tx[:,:,:,-T:]+=torch.full((T,T),-torch.inf,device=q.device).triu_(1)
    tx[:,:,:,s:s+padmask.size(1)]+=padmask[:,None,None,:].float()
    tx=tx.reshape(*rk[:-1],-1)
    t=tx.softmax(-1)@V
    lt=tx.logsumexp(-1,keepdim=True)
    a=(l0-lt).sigmoid()
    b=(l1-lt).sigmoid()
    def fmt(z):return z.view(B,H,T,D).transpose(1,2)
    mass=fmt((b-a)*(m0-t))
    shape=fmt(a*(m1-m0))
    joint=mass+fmt(b*(m1-m0))
    old=fmt(t+a*(m0-t))
    delta={3:mass,4:shape,5:joint,6:fmt(a*(m0-m0)),
           11:mass if layer==gs[0]else None,12:mass if layer==gs[-1]else None,
           13:shape if layer==gs[0]else None,14:shape if layer==gs[-1]else None}
    out=y.clone()
    for ix,add in delta.items():
        if add is not None:out[ix]=(y[ix].float()+add[ix]).to(y.dtype)
    for ix,z in zip([7,8,9,10],[old,old+mass,old+shape,old+joint]):out[ix]=z[ix].to(y.dtype)
    return out,old,old+joint

