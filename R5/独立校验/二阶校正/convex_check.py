"""Synthetic calibration check for a four-parameter logit-space comparator.
The held-out synthetic queries never enter the optimization. No model is called.
"""
import numpy as np,json
from pathlib import Path
from check_second import sm
def lse(z):
    top=z.max(axis=-1,keepdims=True)
    return top+np.log(np.exp(z-top).sum(axis=-1,keepdims=True))

def risk(theta,z,phi,target,grad=False):
    pred=z+np.einsum('nid,d->ni',phi,theta)
    logpred=pred-lse(pred)
    p=np.exp(logpred)
    val=float(np.mean((target*(np.log(target)-logpred)).sum(1)))
    if not grad:return val
    g=np.einsum('nid,ni->d',phi,p-target)/len(p)
    psi=phi-np.einsum('ni,nid->nd',p,phi)[:,None,:]
    h=np.einsum('ni,nid,nie->de',p,psi,psi)/len(p)
    return val,g,h

def fit(theta,z,phi,target):
    x=theta.copy()
    for _ in range(25):
        val,g,h=risk(x,z,phi,target,True)
        assert np.linalg.eigvalsh(h).min()>-1.e-10
        if abs(g).max()<1.e-10:break
        step=np.linalg.solve(h+1.e-10*np.eye(len(x)),g)
        for j in range(24):
            y=np.clip(x-step*2.**(-j),-.5,.5)
            if risk(y,z,phi,target)<=val-1.e-14:break
        else:break
        x=y
    assert risk(x,z,phi,target)<=risk(theta,z,phi,target)+1.e-12
    return x

def make(rng,n,flip):
    # Columns 0..3 have positive skew. Other columns have mild tails.
    k=rng.normal(size=(n,16,8))
    k[:,:,:4]=rng.exponential(size=(n,16,4))-1
    q=rng.normal(size=(n,8))
    q[:,(slice(0,4) if flip else slice(4,8))]*=.15
    q/=2.
    a=k.min(1,keepdims=True);s=(k.max(1,keepdims=True)-a)/3.
    code=np.rint((k-a)/s).astype(int)
    text=rng.normal(size=(n,4))
    exact=np.c_[np.einsum('nd,nid->ni',q,k),text]
    raw=a+s*code
    z=np.c_[np.einsum('nd,nid->ni',q,raw),text]
    F=np.einsum('nd,nid,nidk->nik',q,np.broadcast_to(s,k.shape),np.eye(4)[code])
    phi=np.pad(F,((0,0),(0,4),(0,0)))
    return z,phi,sm(exact),k,raw,code,s,q

def main():
    rng=np.random.default_rng(715)
    z,F,p,k,raw,c,s,q=make(rng,256,False)
    u=np.array([np.sum((k-raw)*s*(c==i))/np.sum(s*s*(c==i)) for i in range(4)])
    mu=fit(u,z,F,p)
    re=(k-raw-s*u[c])
    v=np.array([np.sum((re**2)*(c==i))/np.sum(s*s*(c==i)) for i in range(4)])
    at,g,h=risk(u,z,F,p,True)
    eye=np.eye(4);t=1.e-5
    numgrad=np.array([(risk(u+t*row,z,F,p)-risk(u-t*row,z,F,p))/(2*t) for row in eye])
    numhess=np.array([(risk(u+t*row,z,F,p,True)[1]-risk(u-t*row,z,F,p,True)[1])/(2*t) for row in eye])
    assert abs(numgrad-g).max()<1.e-8 and abs(numhess-h).max()<1.e-8
    out=dict(seed=715,affine_mse=u.tolist(),affine_kl=mu.tolist(),grad_error=float(abs(numgrad-g).max()),
             hess_error=float(abs(numhess-h).max()),smallest_eigenvalue=float(np.linalg.eigvalsh(h).min()),scores={})
    for name,args in [('fit',(z,F,p,k,raw,c,s,q)),('same',make(rng,512,False)),('shift',make(rng,512,True))]:
        zz,phi,P,high,low,ids,steps,Q=args
        base=zz+phi@u
        est=np.pad(((Q[:,None,:]*steps)**2*v[ids]).sum(2),((0,0),(0,4)))
        b=(.5-sm(base))*est
        L=lambda x:risk(np.array([x]),base,b[:,:,None],P)
        grad0=float(((sm(base)-P)*b).sum(1).mean())
        if name=='fit':
            sl=0.;sh=1.
            for _ in range(40):
                lam=(sl+sh)/2
                d=float(((sm(base+lam*b)-P)*b).sum(1).mean())
                if d>=0:sh=lam
                else:sl=lam
            alpha=(sl+sh)/2
            out['alpha_fit_0_to_1']=alpha
            assert L(alpha)<=min(L(0),L(1))+1.e-10
        out['scores'][name]=dict(raw=risk(u*0,zz,phi,P),mse_shift=L(0.),kl_shift=risk(mu,zz,phi,P),
                                 directional_gradient=grad0,taylor=L(1.),damped=L(alpha))
    print(out)
    Path(__file__).with_name('convex_checks.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()

