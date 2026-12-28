"""Design space and exact algebra, no labels. Bit 1 denotes the low-density action."""
from itertools import combinations,permutations
import numpy as np
bits=np.asarray([[(j>>k)&1 for k in range(7)] for j in range(128)])
slice4=np.flatnonzero(bits.sum(1)==3)
single=2**np.arange(7);pairs=list(combinations(range(7),2));twos=np.array([2**i+2**j for i,j in pairs])
A1=np.c_[np.ones(128),bits];A2=np.c_[A1,np.stack([bits[:,i]*bits[:,j] for i,j in pairs],1)]
def mask(seq):return sum(1<<j for j in seq)
def fano(order):
    return sorted(mask(order[(j+i)%7] for i in (0,1,3)) for j in range(7))
def systems():
    # Only 30 distinct incidence systems. Canonical order is fixed before any data.
    return sorted(set(tuple(fano(o)) for o in permutations(range(7))))
designs=systems()
default=fano(range(7))
F=A1[slice4];G=A2[slice4];P1=F@np.linalg.pinv(F);P2=G@np.linalg.pinv(G)
I=np.eye(35);constant=np.ones((35,35))/35
def predict(x,r,c):return x[r]@np.linalg.pinv(x[c]) # shape (#target,#samples)
def moo(y):
    # Complete Fourier transform, +/- basis
    W=(-1.)**(bits@bits.T)
    return W@y/128.
def balanced_forms():
    out=[]
    for chosen in combinations(range(7),4):
        a,b,c,d=chosen
        for T in combinations([j for j in range(7) if j not in chosen],2):
            q=[]
            for xy,uv in [((a,b),(c,d)),((a,c),(b,d)),((a,d),(b,c))]:
                q.append(np.isin(slice4,[127-mask(T+xy),127-mask(T+uv)]).astype(int))
            for p,r in combinations(q,2):out.append(p-r)
    return np.stack(out)
def verify():
    assert len(designs)==30 and len(slice4)==35
    for d in designs:
        x=bits[list(d)];assert np.all(x.T@x==2*np.eye(7)+np.ones((7,7)))
    assert np.linalg.matrix_rank(G)==21 and np.linalg.matrix_rank(F)==7
    D=balanced_forms()
    assert D.shape==(315,35) and np.count_nonzero(D@F)==0
    assert np.allclose(D.T@D,30*(P2-P1)+60*(I-P2))
    l=np.linalg.norm(predict(A1,slice4,default),ord=1,axis=1)
    assert np.isclose(l.max(),2.)
    print("all designs and projections verified",default, l.min(),l.max())
if __name__=='__main__':verify()
