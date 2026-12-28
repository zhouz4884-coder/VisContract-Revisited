"""Fixed-size supports under a shared uniform permutation. Exhaust small permutations to test the expectation identity."""
import itertools,math,json,numpy as np
from probe_summary import R
def design(n,m,L,ring=True):
    a=np.zeros((L,n),int)
    for k in range(L):a[k,((k if ring else 0)*m+np.arange(m))%n]=1
    return a
def risk(z,x):
    L,n,d=z.shape
    f=z-z.mean(1,keepdims=True)
    u=x/x.mean(1,keepdims=True)-1
    gram=np.einsum('lid,kid->lk',f,f)
    return np.sum((u@u.T)*gram)/(n-1)
def all_test():
    rng=np.random.default_rng(5920773);diff=[]
    for n,m,L in [(4,1,7),(5,2,4),(6,2,5),(7,3,4)]:
        ords=np.asarray(list(itertools.permutations(range(n))))
        for shared in (True,False):
            z=rng.normal(size=(1 if shared else L,n,3))
            if shared:z=np.repeat(z,L,axis=0)
            for ring in (True,False):
                x=design(n,m,L,ring)
                sim=np.einsum('lji,lid->jd',x[:,ords]*n/m-1,z)
                exact=np.square(sim).sum(1).mean()
                d=risk(z,x)
                diff.append(abs(exact-d))
                if shared:
                    count=x.sum(0)
                    assert np.isclose(d,(n/m)**2*np.sum((count-count.mean())**2)/(n-1)*np.square(z[0]-z[0].mean(0)).sum())
        q,r=divmod(L*m,n)
        ys=design(n,m,L).sum(0)
        assert set(ys)<=set([q,q+1]) and np.isclose(ys.var()*n,r*(n-r)/n)
    assert max(diff)<1.e-9
    n,m,L=256,16,29
    q,r=divmod(L*m,n);p=m/n
    # Counterexample: opposite rows cancel exactly when the same positions are reused.
    u=rng.normal(size=(n,4));z=np.stack([u,-u])
    bad=risk(z,design(n,m,2));good=risk(z,design(n,m,2,False))
    assert bad>0 and abs(good)<1e-10
    out=dict(tests=len(diff),max_error=float(max(diff)),n=n,m=m,L=L,ring_energy=r*(n-r)/n,
            independent_energy=n*L*p*(1-p),shared_energy=n*L*L*p*(1-p),opposite_ring=bad,opposite_shared=good)
    (R/'coverage_math.json').write_text(json.dumps(out,indent=1)+'\n')
    print(out)
if __name__=='__main__':all_test()