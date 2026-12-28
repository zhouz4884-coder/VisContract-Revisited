"""Real one-bit encoding/decoding, synthetic signed projection identity and frozen-readout trace.
CPU synthetic only. Run python -I -B one_bit_check.py in this directory.
"""
import sys, os, math, hashlib, json, types, itertools, importlib.util
from pathlib import Path
import numpy as np
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['HF_HUB_OFFLINE']='1'
sys.dont_write_bytecode=True
import torch
torch.set_num_threads(2)
torch.manual_seed(81228)
from types import SimpleNamespace
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
import prior, bits, quant

def official_local_trace():
    # Do not load any model. The only stubbed method is the framework parent constructor.
    engine=types.ModuleType("engine4")
    engine.Read=object
    engine.Model=engine.digest=engine.write=None
    engine.DT=torch.bfloat16
    sys.modules['engine4']=engine
    sys.modules['visual']=types.ModuleType("visual")
    import fisher8 as f
    torch.manual_seed(871)
    D=256;G=3;H=2;T=5;N=33;s=3
    q=torch.randn((1,G*H,T,D)).bfloat16()
    k,v=[torch.randn(1,H,T,D).bfloat16()for _ in range(2)]
    pk,pv=[torch.randn(1,H,N+s,D).bfloat16()for _ in range(2)]
    keep=torch.tensor([4,12,26])
    obj=SimpleNamespace(p=SimpleNamespace(blocks=[(pk,pv)],model=SimpleNamespace(rule={'owner':[0]}),
             end=N+s,n=N,m=len(keep),keep=keep+s),delta=[],error=[],conditional=[],total=[])
    scale=1/16
    def candidate(a,b,thin=False):
        K=torch.cat([pk[:,:,:s],a,k],dim=2).double().repeat_interleave(G,1)
        V=torch.cat([pv[:,:,:s],b,v],dim=2).double().repeat_interleave(G,1)
        scores=q.double()@K.transpose(-1,-2)*scale
        scores[:,:,:,-T:]+=torch.full((T,T),-torch.inf).triu(1)
        if thin:scores[:,:,:,s:s+len(keep)]+=float(torch.tensor(math.log(N/len(keep))).bfloat16())
        return (scores.softmax(-1)@V).transpose(1,2)
    true=candidate(pk[:,:,s:],pv[:,:,s:])
    f.Experiment.frozen(obj,0,q,k,v,scale,true)
    src=pk[:,:,s:],pv[:,:,s:]
    options=[[quant.encode(quant.prepare(value,0,i),0,i,z)for z in range(1,6)]for i,value in enumerate(src)]
    delta=torch.cat([candidate(aa,bb)-true for aa,bb in itertools.product(*options)])
    row_delta=candidate(src[0].index_select(2,keep),src[1].index_select(2,keep),True)-true
    cost=torch.cat([row_delta,delta]).square().sum(-1).mean((1,2))
    maxerr=float((obj.total[0]-cost).abs().max())
    direction=obj.delta[0].double().reshape_as(delta)
    relerr=float((direction-delta).norm()/delta.norm())
    print('26 direct attention vs frozen costs',maxerr,'BF16 difference vector rel-L2',relerr)
    assert maxerr<1e-4 and relerr<.006
def onebit():
    k=torch.zeros(1,1,2,256,dtype=torch.bfloat16)
    k[0,0,0,0]=1
    k[0,0,0,1]=.5
    k[0,0,1]=-k[0,0,0]
    v=k.clone()
    v[...,1]=0
    q=torch.zeros(256,dtype=torch.float64)
    q[0]=-10.
    q[1]=40.
    def encode_decode(x,side,b):
        src=quant.prepare(x,0,side)
        buf=quant.encode(src,0,side,b,True)
        y=quant.decode(buf,0,side,b,1,2,256,'cpu')
        assert torch.equal(y,quant.encode(src,0,side,b))
        if b==1:
            z=src[1]
            sign=z.sign()
            approx=sign*z.abs().mean(-1,keepdims=True)
            estimate=approx@quant.rotation(256,0,side,torch.device("cpu")).T+src[0].float()
            print('mean-absolute sign limit vs stored max err',side,float((estimate-y.float()).abs().max()))
        return y
    def run(K,V):
        a=(K[0,0].double()@q).softmax(0)
        o=(a@V[0,0].double())[0]
        return torch.stack([o*10,-o*10])
    z=run(k,v)
    p=z.softmax(0)
    for b in [1,2,3,4,5]:
        a=encode_decode(k,0,b)
        y=encode_decode(v,1,4-b if b in [1,2,3] else b)
        z2=run(a,y)
        delta=z2-z
        kl=float((p*(z.log_softmax(0)-z2.log_softmax(0))).sum())
        fisher=float((p*(delta-(p@delta))**2).sum()/2)
        print('K bits',b,'V bits',4-b if b in [1,2,3] else b,'k0',a[0,0,0,:2].tolist(),'attention logits',(a[0,0].double()@q).tolist(),
              'KL',kl,'Fisher',fisher,'top changed',bool(z.argmax()!=z2.argmax()))
        if b==1:assert kl>19.99 and fisher<1.66e-6
        if b==2:assert kl<1e-6 and torch.equal(z.argmax(),z2.argmax())
def covariance():
    # Fully enumerate 2^{T*V} signs, no Monte Carlo. Leading power of KL for affine response.
    rng=np.random.default_rng(216)
    T,V,H=2,4,3
    p=rng.random((T,V));p/=p.sum(1,keepdims=True)
    x=np.array(list(itertools.product([-1.,1.],repeat=T*V))).reshape(-1,T,V)
    u=x*np.sqrt(p)
    t=u-p*u.sum(-1,keepdims=True)
    mat=np.zeros((T*V,T*V))
    for i in range(T):
        sl=slice(V*i,V*(i+1))
        mat[sl,sl]=np.diag(p[i])-np.outer(p[i],p[i])
    F=np.einsum('ij,ik->jk',t.reshape(len(x),-1),t.reshape(len(x),-1),optimize=False)/len(x)
    np.testing.assert_allclose(F,mat,rtol=1e-12,atol=1e-13)
    d=rng.normal(size=(H,T,V))
    projections=np.einsum('itv,htv->ih',t,d)
    rule=(projections.sum(1)**2).sum()/(2*T*len(x))
    vec=d.sum(0).ravel()
    assert np.isclose(rule,np.einsum('i,ij,j->',vec,mat,vec,optimize=False)/(2*T))
    print('cov max error',abs(F-mat).max(),'coherent risk',rule,'reader-diagonal risk',np.mean((projections**2).sum(1))/(2*T))
if __name__=="__main__":
    with torch.no_grad():
        covariance()
        onebit()
        official_local_trace()
    print('PASS synthetic checks')

