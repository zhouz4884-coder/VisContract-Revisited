"""Two-stage tile reduction for GQA visual routing, no [H,T,N] attention map stored.
The math is the same as score(); floating-point rankings are explicitly audited."""
import triton
import triton.language as tl
import torch
import torch.nn.functional as F
import thinstore as t
@triton.jit
def _reduce(Q,K,M,Y,N,V,L,G:tl.constexpr,S:tl.constexpr,PART:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    tile=tl.program_id(0)
    qblock=tl.program_id(1)
    h=tl.program_id(2)
    m=qblock*BM+tl.arange(0,BM);n=tile*BN+tl.arange(0,BN);d=tl.arange(0,128)
    q=tl.load(Q+((h*(G*L)+m[:,None])*128+d[None,:]),m[:,None]<G*L,0.0)
    key=tl.load(K+((h*N+n[None,:])*128+d[:,None]),n[None,:]<N,0.0)
    score=tl.dot(q,key,out_dtype=tl.float32)*S
    if PART:
        valid=(n[None,:]<=N-L+(m%L)[:,None]) & (n[None,:]<N)
        score=tl.where(valid,score,-float('inf'))
        mx=tl.max(score,1)
        offset=tl.where(mx==-float('inf'),0.,mx)
        ans=offset+tl.log(tl.sum(tl.exp(score-offset[:,None]),1))
        tl.store(M+(h*G*L+m)*tl.cdiv(N,BN)+tile,ans,m<G*L)
    else:
        den=tl.load(M+h*G*L+m,m<G*L,0.)
        ans=tl.sum(tl.where(m[:,None]<G*L,tl.exp(score-den[:,None]),0.),0)
        tl.store(Y+(h*tl.cdiv(G*L,BM)+qblock)*V+n,ans,n<V)
def stream(q,k,w,scale):
    H,V,D=k.shape;G=q.shape[0]//H;L=q.shape[1];N=V+w.shape[1]
    assert D==128 and q.dtype==k.dtype==torch.bfloat16
    q=q.contiguous();key=torch.cat([k,w],1).contiguous()
    bm=32;bn=64;mq=triton.cdiv(G*L,bm)
    accum=torch.empty((H,G*L,triton.cdiv(N,bn)),device='cuda',dtype=torch.float32)
    part=torch.empty((H*mq,V),device='cuda',dtype=torch.float32)
    _reduce[(triton.cdiv(N,bn),mq,H)](q,key,accum,part,N,V,L,G,scale,True,bm,bn,num_warps=4)
    lse=torch.logsumexp(accum,-1)
    _reduce[(triton.cdiv(V,bn),mq,H)](q,key,lse,part,N,V,L,G,scale,False,bm,bn,num_warps=4)
    z=part.sum(0)/(H*G*L)
    return F.avg_pool1d(z[None,None],5,1,2,count_include_pad=False).flatten()
if __name__=='__main__':
    import math
    torch.manual_seed(73)
    for H,G in [(4,7),(8,4)]:
        for L,V in [(1,120),(7,200),(29,1001),(37,3008)]:
            rd=lambda *s:torch.randn(*s,128,device='cuda',dtype=torch.bfloat16)
            q=rd(H*G,L);k=rd(H,V);w=rd(H,L+16);s=128**-.5
            a=t.score(q,k,w,s);b=stream(q,k,w,s)
            torch.testing.assert_close(a,b,rtol=2e-5,atol=3e-9)
            print(H,G,L,V,float((a-b).abs().max()),torch.equal(t.choose(a,V//4),t.choose(b,V//4)))
    print('completed 8')
