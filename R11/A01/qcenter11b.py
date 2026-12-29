"""Same Qwen visual shift written in max-centered coordinates before FP32 rounding.
The profiled residual is still measured in the native BF16 operator. No branch by endpoint."""
import torch
import aa10_ops as op
def components(q,kj,ki,v,txt_mask,s,e,scale,dtype=torch.float32):
    q=q.to(dtype);kj=kj.to(dtype);ki=ki.to(dtype);v=v.to(dtype)
    tk=torch.cat([kj[:,:,:s],kj[:,:,e:]],2)
    tv=torch.cat([v[:,:,:s],v[:,:,e:]],2)
    zj=op.scores(q,kj[:,:,s:e].contiguous(),scale)
    zi=op.scores(q,ki.contiguous(),scale)
    tx=op.scores(q,tk,scale,torch.nn.functional.pad(txt_mask,(s,0),value=0.))
    return zj,zi,tx,v,tv
def tile_mul(weight,value):
    # Independent length-32 block products. Tree sum keeps dominant text terms from
    # crossing the full ~3000 visual summands inside a sequential FP32 dot.
    b,H,T,w=weight.shape;h=value.size(1);d=value.size(-1)
    if w<=64:return op._mul(weight,value)
    n=(w+31)//32
    if w%32:
        weight=torch.nn.functional.pad(weight,(0,32*n-w))
        value=torch.nn.functional.pad(value,(0,0,0,32*n-w))
    w=weight.reshape(b,h,H*T//h,n,32).transpose(2,3)
    v=value.reshape(b,h,n,32,d)
    out=w@v
    return out.sum(2).reshape(b,H,T,d)
def parts(z):
    hi=z.amax(-1,keepdim=True)
    dif=z-hi
    return hi,dif.logsumexp(-1,keepdim=True),dif
def contrast(a,b):
    return (a[0]-b[0])+(a[1]-b[1])
def local(q,kj,ki,v,txt_mask,s,e,scale,dtype=torch.float32):
    zj,zi,tx,v,tv=components(q,kj,ki,v,txt_mask,s,e,scale,dtype)
    j=parts(zj);i=parts(zi);t=parts(tx)
    m=tile_mul(zj.softmax(-1),v[:,:,s:e]);tv=tile_mul(tx.softmax(-1),tv)
    aj=contrast(j,t).sigmoid();ai=contrast(i,t).sigmoid()
    sj=aj*m+(1.-aj)*tv;si=ai*m+(1.-ai)*tv
    diff=(ai-aj)*(m-tv)
    # Joint variant is independently normalized across all positions, including the causal tail.
    c=torch.maximum(i[0],t[0]);it=(i[0]-c)+(i[1]-j[1])
    text=tx-c
    im=j[2]+it
    z=torch.cat([text[...,:s],im,text[...,s:]],-1)
    joint=tile_mul(z.softmax(-1),v)
    return diff,sj,si,joint,ai,aj
def shifted(q,kj,ki,s,e,mask,scale):
    zj=op.scores(q.float(),kj[:,:,s:e].contiguous().float(),scale)
    zi=op.scores(q.float(),ki.contiguous().float(),scale)
    i=parts(zi);j=parts(zj)
    offset=contrast(i,j)
    b=offset.to(torch.bfloat16)
    shifted=mask.expand(-1,q.size(1),-1,-1).contiguous().clone()
    shifted[...,s:e]+=b
    return shifted,offset.squeeze(-1),b.float().squeeze(-1)
