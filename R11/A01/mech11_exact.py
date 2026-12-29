"""CPU numerical controls for both §5.3 formulas, including Q-sized support."""
import math
import torch
from mech11 import _diag4
from aa10_repair import _local
from aa10_ops import scores
from torch.nn import functional as F

def sdpa(mod,q,k,v,mask,**kw):
    return F.scaled_dot_product_attention(q,k.repeat_interleave(q.size(1)//k.size(1),1),
        v.repeat_interleave(q.size(1)//k.size(1),1),mask,is_causal=False,scale=kw['scaling']).transpose(1,2).contiguous(),None

def controls(h,H,d,n,T,s=5):
    allvals=[]
    t=s+n
    L=t+T
    scale=d**-.5
    q=torch.randn(1,H,T,d,dtype=torch.bfloat16)
    k0,k1,v=torch.randn(3,1,h,L,d,dtype=torch.bfloat16)
    k1[:,:,:s]=k0[:,:,:s];k1[:,:,t:]=k0[:,:,t:]
    mask=torch.zeros((1,1,T,L),dtype=q.dtype)
    mask[:,:,:,-T:]+=torch.full((T,T),-torch.inf,dtype=q.dtype).triu_(1)
    for i in [0,1]:
        for j in [0,1]:
            ki,kj=(k0,k1)[i],(k0,k1)[j]
            y=sdpa(None,q,kj,v,mask,scaling=scale)[0]
            first,other,raw,diag,ref=_diag4(sdpa,None,q,kj,v,ki[:,:,s:t],s,t,mask,y,{'scaling':scale},True)
            diff,yj,yi,ys,_,_,_=_local(q,kj,ki[:,:,s:t],v,mask[...,t:],s,t,scale,torch.float64)
            # Independent per-head joint-softmax denominator and group selection.
            independent=[]
            for r in range(H):
                group=r//(H//h);head=q[0,r].double()*scale;K=kj[0,group].double();V=v[0,group].double()
                src=ki[0,group,s:t].double()
                z=head@K.T+mask[0,0]
                w=z[:,s:t];u=head@src.T
                z[:,s:t]=w+(u.logsumexp(-1)-w.logsumexp(-1))[:,None]
                independent.append(z.softmax(-1)@V)
            expected=torch.stack(independent,0).unsqueeze(0)
            values=[float((u-expected).abs().max())for u in (yj+diff,yi,ys)]
            assert max(values)<1.e-9
            assert float(diag[:,8:10].max())<=1
            if i==j:
                assert torch.equal(y,first)and torch.equal(y,other)and torch.equal(y,raw)
            allvals.append((max(values),float(diag[:,7].max()),float(diag[:,8:10].max())))
    return tuple(max(a)for a in zip(*allvals))

if __name__=='__main__':
    torch.manual_seed(6122911);torch.set_num_threads(2)
    for shape in ((1,8,512,260,1),(2,8,256,256,33),(4,28,128,3038,1),(4,28,128,3038,79)):
        print('heads/positions',shape,'fp64_abs/fp32_abs/ratio',controls(*shape),flush=True)
