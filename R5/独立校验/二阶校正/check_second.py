"""CPU-only synthetic checks. No model, page, artifact or private source data is read."""
from pathlib import Path
import math,json,sys,itertools
import mpmath as mp
import numpy as np

BASE=Path(__file__).resolve().parent
SEED=76103
mp.mp.dps=45
def sm(z):
    t=np.exp(z-z.max(axis=-1,keepdims=True))
    return t/t.sum(axis=-1,keepdims=True)
def kl(p,q):
    return float((p*(np.log(p)-np.log(q))).sum())
def odds2(p,v):
    # Exact for one row/one tied group with score noise +/-sqrt(v).
    h=2*np.sinh(np.sqrt(v)/2)**2
    return np.log1p((1-p)*h)-np.log1p(p*h)
def corr(p,S):
    return np.diag(S)/2-S@p

def derivative_check():
    rng=np.random.default_rng(SEED)
    hj=[];fd=[];vg=[]
    for i in range(50):
        n=3+i%6
        z=rng.normal(size=n)
        U=rng.normal(size=(n,3))
        if i%5==0:U[:]=U[0]
        if i%5==1:U[-2:]=0
        S=U@U.T
        p=sm(z); J=np.diag(p)-np.outer(p,p)
        formula=J@corr(p,S)
        vt=.5*(np.diag(S)[:,None]+np.diag(S)[None,:]-2*S)@p
        vg.append(np.max(np.abs(formula-J@vt)))
        # Independent order-two scalar forward automatic differentiation
        # on the computational graph, using 45-digit multiprecision jets.
        # Each tuple stores (value, first derivative, second derivative).
        def deriv(direction):
            numer=[]
            for a,b in zip(z,direction):
                v=mp.exp(mp.mpf(float(a)));t=mp.mpf(float(b))
                numer.append((v,v*t,v*t*t))
            s,sp,spp=map(mp.fsum,zip(*numer))
            inv=1/s,-sp/(s*s),2*sp**2/s**3-spp/s**2
            return np.array([float(x[2]*inv[0]+2*x[1]*inv[1]+x[0]*inv[2]) for x in numer])
        checked=.5*sum(deriv(t) for t in U.T)
        hj.append(float(abs(formula-checked).max()))
        eps=2e-4
        finite=sum((sm(z+eps*x)+sm(z-eps*x)-2*p)/(2*eps**2) for x in U.T)
        fd.append(float(abs(formula-finite).max()))
        assert abs(formula.sum())<1e-12
    assert max(hj)<2e-12 and max(vg)<2e-12 and max(fd)<2.e-6
    return dict(n=len(hj),hessian_max=max(hj),difference_variance_max=max(vg),central_fd_max=max(fd))

def quadrature():
    # Standard normal quadrature in one dimension, and exact finite sums for the other laws.
    x,w=np.polynomial.hermite.hermgauss(100)
    models={'normal':(x*math.sqrt(2),w/math.sqrt(math.pi)),
            'symmetric':(np.array([-1.,1.]),np.array([.5,.5])),
            'skew':(np.array([-1/math.sqrt(2),math.sqrt(2)]),np.array([2/3,1/3]))}
    z=np.log([.8,.2]);p=sm(z)
    out={}
    for name,(nodes,weights) in models.items():
        assert abs(weights@nodes)<1e-12 and abs(weights@(nodes**2)-1)<1e-12
        tab=[]
        for s in (.00625,.0125,.025,.05,.1,.2,.5,1.,2.,3.):
            true=weights@sm(z+np.column_stack([nodes*s,0*nodes]))
            second=sm(z+np.array([(.5-p[0])*s*s,0.]))
            two=sm(z+np.array([odds2(p[0],s*s),0.]))
            if name=='symmetric':np.testing.assert_allclose(true,two,atol=5e-15)
            assert true[0]>.5
            tab.append(dict(sd=s,truth=float(true[0]),second=float(second[0]),two=float(two[0]),
                            err2=abs(float(second[0]-true[0])),err_two=abs(float(two[0]-true[0]))))
        slope=np.log2(tab[1]['err2']/tab[0]['err2'])
        out[name]=dict(local_order=float(slope),order_at_05_to_10=float(np.log2(tab[4]['err2']/tab[3]['err2'])),points=tab)
    # Check all Gaussian means against a second quadrature order around the high-noise point.
    y,w2=np.polynomial.hermite.hermgauss(160)
    y*=math.sqrt(2)
    val=float(w2@sm(z+np.column_stack([3*y,0*y]))[:,0]/math.sqrt(math.pi))
    out['normal']['gauss_160_at_3']=val
    out['normal']['gauss_delta_3']=abs(val-out['normal']['points'][-1]['truth'])
    assert 3.8<out['normal']['local_order']<4.2 and 2.8<out['skew']['local_order']<3.2
    return out

def monte_carlo():
    N=65536
    rng=np.random.default_rng(SEED)
    z=np.log([.32,.27,.21,.13,.07])
    p=sm(z);V=np.array([[1.,1.],[.1,-.8],[.6,.2],[.7,-.2],[.4,.7]])
    U=np.array([[1.,0.],[0.,1.],[.4,-.7],[0.,0.],[0.,0.]])
    cases={'independent':np.diag([1.,.65,.38,0,0]),
           'all_shared':np.ones((5,1)),
           'vision_shared':np.array([1.,1.,1.,0.,0.])[:,None],
           'anticorrelated':np.array([1.,-1.,0.,0.,0.])[:,None],
           'mixed':U}
    out=[]
    for key,A in cases.items():
        # Antithetic pairs are sampling units; each sign is not an independent run.
        y=rng.standard_normal((N,A.shape[1]))@A.T
        for sigma in (.15,.5,1.25,2.5):
            S=sigma*sigma*(A@A.T);v=np.diag(S)
            samples=.5*(sm(z+sigma*y)+sm(z-sigma*y))
            m=samples.mean(0)
            sem=samples.std(0,ddof=1)/math.sqrt(N)
            B=corr(p,S)
            diag=(.5-p)*v
            alt={'base':p,'jensen_plus':sm(z+v/2),'jensen_minus':sm(z-v/2),'indep':sm(z+diag),
                 'full_cov':sm(z+B),'wrong_sign':sm(z-B),'odds2_indep':sm(z+odds2(p,v))}
            if key=='vision_shared':
                a=p[:3].sum()
                np.testing.assert_allclose(B[:3],(.5-a)*sigma**2,atol=1e-12)
                alt['odds2_group']=sm(z+np.r_[np.repeat(odds2(a,sigma**2),3),0.,0.])
            if key=='all_shared':
                np.testing.assert_allclose(alt['full_cov'],p,atol=1e-14)
                np.testing.assert_allclose(m,p,atol=1e-12)
            for method,q in alt.items():
                assert abs(q.sum()-1)<1e-12 and q.min()>0
                out.append(dict(case=key,sigma=sigma,method=method,excess_forward_KL=max(0.,kl(m,q)),
                                tv=float(abs(m-q).sum()/2),exact_mc_mass=float(m[:3].sum()),
                                estimated_mass=float(q[:3].sum()),max_prob_sem=float(max(sem)),
                                value_regret=float(np.square((m-q)@V).sum())))
    return out

def covariance_check():
    # Coefficient of h^2 in a joint K/V perturbation, holding query fixed.
    z=np.log([.55,.25,.20]);p=sm(z)
    A=np.array([[1.0,.5],[-.5,.25],[0.,0.]])
    V=np.array([[.3],[.3],[.3]])
    B=np.array([[[1.,-.5]], [[-.3,1.]], [[0.,0.]]])
    J=np.diag(p)-np.outer(p,p)
    term1=V.T@J@corr(p,A@A.T)
    term2=np.einsum('ik,kd,imd->m',J,A,B)
    def fn(h,u):
        return sm(z+h*A@u)@(V+h*np.einsum('ijd,d->ij',B,u))
    out=[]
    for h in (.02,.1,.5):
        true=np.mean([fn(h,np.array(x)) for x in itertools.product([-1.,1.],repeat=2)],axis=0)
        no_cross=p@V+h*h*term1;with_cross=no_cross+h*h*term2
        out.append(dict(scale=h,truth=float(true[0]),without_cross=float(no_cross[0]),with_cross=float(with_cross[0])))
    assert abs(out[0]['truth']-out[0]['with_cross'])<1e-7
    return out

def main():
    data=dict(seed=SEED,numpy=np.__version__,mpmath=mp.__version__,python=sys.version.split()[0],
              derivative=derivative_check(),quadrature=quadrature(),mc=monte_carlo(),kv_covariance=covariance_check())
    (BASE/'second_order_checks.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    print(data['derivative'])
    for k,v in data['quadrature'].items():print(k,v['local_order'],v['points'][-1])
    print(data['kv_covariance'])
if __name__=='__main__':main()

