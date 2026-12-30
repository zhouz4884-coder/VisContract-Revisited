"""Independent numerical fixtures for R12 §4, §6 and §8; no old experiment imports."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import geo12 as g
from types import SimpleNamespace as Box

def case():
    x=torch.tensor([[4.,-4.,1.],[2.,3.,4.],[-6.,1.,-5.]],dtype=torch.float64)
    assert torch.equal(x.mean(0),torch.zeros_like(x[0]))
    h=x.sign()*x.abs().mean(1,keepdim=True)
    assert h.mean(0).square().sum()>0
    p=torch.tensor([[1.,0.,0.],[1./3]*3,[.1,.2,.7]],dtype=x.dtype)
    a=torch.ones(1,3,dtype=x.dtype)*.7
    v={'F':x[None],'L':h[None],'P':1.5*h[None]};mu=torch.zeros(1,1,3,dtype=x.dtype)
    t=torch.zeros(1,3,3,dtype=x.dtype)
    truth=a[...,None]*(p@x)
    terms=g._vterms(Box(p=p[None]),a,v,mu,1.5,t,truth)
    assert terms['V_zero'].sum()==0
    b=1+terms['V_num']/terms['d2']
    np.testing.assert_allclose(b[0,:2],[1.,0.],atol=1.e-12)
    np.testing.assert_allclose(terms['K_num'],0.,atol=1.e-12)
    explicit=h@(x-h).T
    np.testing.assert_allclose(explicit.diag(),0.,atol=1.e-12)
    np.testing.assert_allclose(terms['V_cross'][0],.7**2*(p@explicit@p.T).diagonal(),atol=1.e-12)
    np.testing.assert_allclose(terms['V_E_ideal'],terms['V_E_fit'],atol=1.e-12)
    q=p.roll(1,1)
    terms=g._vterms(Box(p=q[None]),a,v,mu,1.5,t,truth)
    pred=1+(terms['V_num']+terms['K_num'])/terms['d2']
    v0=.7*q@h
    np.testing.assert_allclose(pred[0],(v0*truth[0]).sum(1)/v0.square().sum(1),atol=1.e-12)
    assert terms['K_num'].abs().max()>0
    v['L']=h[None]*0
    deg=g._vterms(Box(p=p[None]),a,v,mu,1.5,t,truth)
    assert deg['V_zero'].sum()==3 and deg['d2_ok'].sum()==0

def stress(D,H,n,h,amplitude):
    gen=torch.Generator().manual_seed(6123012)
    rand=lambda *s:torch.randn(*s,generator=gen).bfloat16()
    q=rand(1,H,4,D).float()*.25
    kk=rand(1,h,4,D);vv=(rand(1,h,4,D).float()*4).bfloat16()
    K={i:rand(h,n,D)for i in 'FLPG'};V={i:(rand(h,n,D).float()*4).bfloat16()for i in 'FLP'}
    q[:,:,:,0]=-amplitude;kk[:,:,:,0]=1.
    for k in K.values():k[:,:,0]=1.
    extra=(rand(h,8,D),rand(h,8,D));extra[0][:,:,0]=1
    c=g._center(V['F'],V['L'],'rot')
    vals,names=g._site((q,kk,vv),K,V,extra,c,1.5,torch.zeros(h,H//h,dtype=torch.float64),g._rules(True,False,True),rand(672,H*D),256)
    v=lambda k:float(vals[:,:,names.index(k)].max())
    assert v('fp32_ratio')<=1 and v('fp64_ratio')<1.e-10
    assert v('V_poly_check')<1.e-10 and v('beta_polar')<1.e-10
    print('synthetic',D,H,n,h,'fp32_ratio',v('fp32_ratio'),'fp64',v('fp64_ratio'),'FP32_vs_FP64',v('fp32_vs_fp64'))

def projection():
    gen=torch.Generator().manual_seed(61012)
    for chunk in (1,7,16):
        e=torch.randn((5,3,8),generator=gen,dtype=torch.float64)
        W=torch.randn((13,24),generator=gen,dtype=torch.float64)
        a,b=g.project(e,W,chunk)
        np.testing.assert_allclose(b[:,0],(e.reshape(5,-1)@W.T).square().sum(-1),rtol=1e-12,atol=1e-12)
        for h in range(3):
            np.testing.assert_allclose(a[:,h],(e[:,h]@W[:,h*8:h*8+8].T).square().sum(-1),rtol=1e-12,atol=1e-12)
if __name__=='__main__':
    torch.set_num_threads(3)
    case();projection()
    stress(128,28,3023,4,4500.)
    stress(512,8,1024,1,350.)
    print('PASS synthetic LS, cross terms, near-zero, output projection and extreme-logit checks')

