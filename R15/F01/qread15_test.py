"""Synthetic-only checks for qread15 (requires torch, NumPy and R14 modules)."""
import os,sys,math
from pathlib import Path
if os.name=='nt':os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'R14/Pilot01'))
import torch
from types import SimpleNamespace
import qread15 as u
from calc14 import feat
def run():
    torch.manual_seed(1501);torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    n=55;s=4;d=8;h=2;H=8;g=H//h
    kx=torch.nn.functional.normalize(torch.randn(h,n,d),dim=-1)
    beta=.7+torch.rand(H);head=torch.rand(H);theta=torch.tensor([.05,-.02])
    setup=dict(model='Q',beta=[beta.tolist()],owner=[0],thetaKN=[theta.tolist()],head={'actual':[head.tolist()]},t_equal=.238)
    for L in [1,16,67]:
        width=n+s+L
        K=torch.randn(1,h,width,d).bfloat16()
        V=torch.randn(1,h,width,d).bfloat16()
        q=torch.randn(1,H,L,d).bfloat16()
        mask=torch.zeros(1,1,L,width,dtype=torch.bfloat16)
        mask[...,n+s:]=torch.triu(torch.full((L,L),-torch.inf),1)
        z=(q[0].double()@K[0].repeat_interleave(g,0).transpose(-1,-2).double())*d**-.5+mask[0]
        p=z.softmax(-1)
        val=V[0].repeat_interleave(g,0).double()
        y=(p@val).transpose(0,1).bfloat16()[None]
        base=z[...,s:s+n];p0=base.softmax(-1)
        a=p[...,s:s+n].sum(-1,keepdim=True)
        m=SimpleNamespace(s=s,cut=s+n)
        def native(*args):return y,None
        for name in ['raw','half','full','head','equal','dKN']:
            reader=u.make(s,n,name,setup,'actual','cpu',{0:kx},native)
            out=reader(m,None,None,0,q,K,V,mask,dict(scaling=d**-.5),L==1)[0]
            probs=[]
            for j in range(L):
                zs=base[:,j];w=beta[:,None]*zs
                if name=='dKN':
                    w=w+theta[0]*feat(zs,kx)+theta[1]*feat(zs,None)
                    p1=w.softmax(-1)
                else:
                    t=head[:,None] if name=='head' else {'raw':0.,'half':.5,'full':1.,'equal':setup['t_equal']}[name]
                    p1=(1-t)*p0[:,j]+t*w.softmax(-1)
                probs.append(p1)
            prob=torch.stack(probs,1)
            expected=(y[0].double()+(a*((prob-p0)@val[:,s:s+n])).transpose(0,1)).bfloat16()[None]
            assert torch.equal(expected,out),name
            assert reader.audit()['rows']==L
    print('PASS qread15: BF16 end-to-end GQA/mask/chunk/mix/KN 18 cases.')
if __name__=='__main__':run()
