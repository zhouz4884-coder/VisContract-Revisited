"""Independent algebra, bf16 packet tests and fake query path. CPU only."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
os.environ['CUDA_VISIBLE_DEVICES']=''
from q9_core import *
torch.set_num_threads(1)
torch.manual_seed(1102)
def main():
    count=0
    for b in (2,3):
        for n in [33,128,321]:
            for side in [0,1]:
                x=torch.randn(1,H,n,D,dtype=DT)
                p=codec.prepare(x,R,side)
                raw=codec.encode(p,R,side,b,True)
                assert len(raw)==codec.rate(D,H,n,b)
                assert torch.equal(codec.encode(p,R,side,b),codec.decode(raw,R,side,b,H,n,D,'cpu'))
                count+=1
    n,s,t=69,3,4
    page=SimpleNamespace(n=n,s=s,cut=n+s,emb=torch.randn(n,35),
        bank=[tuple(torch.randn(1,H,n+s,D,dtype=DT)for j in range(2)) for k in range(L)])
    p=code_page(page);assert p['verified']==112
    B=len(ARMS)
    class_q={}
    query=[]
    for name,k,_,_ in ARMS:
        key=LAY[k][:R]
        if key not in class_q:class_q[key]=torch.randn(28,t,D,dtype=DT)
        query.append(class_q[key])
    q=torch.stack(query)
    m=torch.stack([page.masks[LAY[k][R]]for _,k,_,_ in ARMS])
    K,V=(torch.cat((page.bank[R][i][:,:,:s].expand(B,-1,-1,-1),torch.cat([page.data[R][LAY[k][R]][i] for _,k,_,_ in ARMS],0),torch.randn(B,H,t,D,dtype=DT)),2) for i in [0,1])
    # Use same suffix state when the model has the same upstream.
    for j,(_,k,_,_) in enumerate(ARMS):
        src=INDEX[k]
        K[j,:,-t:]=K[src,:,-t:];V[j,:,-t:]=V[src,:,-t:]
    scale=D**-.5
    logits=(q.float()@K.repeat_interleave(7,dim=1).float().transpose(-2,-1))*scale
    logits[:,:,:,s:s+n]+=m[:,None,None,:]
    y=(logits.softmax(-1)@V.repeat_interleave(7,dim=1).float()).transpose(1,2).contiguous()
    stats={};z=intervene(q,K,V,m,y,s,s+n,scale,ARMS,stats)
    assert torch.equal(y[:,:-1],z[:,:-1])
    mx=max(u['recon_max']for u in stats['head'].values())
    assert mx<1e-5
    for a in ('full','u33','u33_self','u33_noop','grid00','wrong00'):
        assert torch.equal(y[INDEX[a]],z[INDEX[a]])
    for u in ('u33_fixQ','u33_fixKV','u22_fixQ','u22_fixKV','lo_fixQ','lo_fixKV'):
        assert stats['head'][u]['patched2']>0
    d=torch.randn(B,28,D)
    assert torch.allclose(d.norm(dim=-1),unit_sham(d).norm(dim=-1),rtol=1e-5)
    assert (d*unit_sham(d)).sum(-1).abs().max()<1e-5
    print('codec pairs',count,'page',p['verified'],'arms',B,'max abs reconstruction',mx)
if __name__=='__main__':main()

