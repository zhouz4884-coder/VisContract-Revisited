"""NumPy reference checks for R9. Synthetic identities only. No GPU or checkpoints.

All projections have the same teacher trajectory, probe bank, and normalization.
An adjoint of the anchor model is needed for real h. See the protocol.
"""
import numpy as np
from r9_seed import mixed_read


def softmax(x):
    y=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return y/y.sum(axis=-1,keepdims=True)


def image_read(q,k,v,scale):
    """One reader. Last dimension is channel, penultimate is position/time.
    Expand GQA explicitly before using this dense test reference.
    """
    return softmax((q @ np.swapaxes(k,-2,-1))*scale) @ v


def image_mixed(q_u,q_c,k_v,v_v,k_c,v_c,scale):
    def m(q,k,v):
        return image_read(q,k,v,scale)
    return mixed_read(m(q_u,k_v,v_v),m(q_u,k_c,v_c),m(q_c,k_v,v_v),m(q_c,k_c,v_c))


def mixed_integral_1d_query(q_u,q_c,k_v,v_v,k_c,v_c,scale,nodes=32):
    """One vector query, no batch. Linear scaled logits, finite score inputs.
    Gauss-Legendre reference for the integrated change in query sensitivity.
    For production use the 4 direct reads, not numerical integration.
    """
    pts,weights=np.polynomial.legendre.leggauss(nodes)
    dq=q_u-q_c
    def apply(q,k,v):
        p=softmax((k@q)*scale)
        dv=v-p@v
        return (p*((k@dq)*scale))@dv
    return sum(.5*w*(apply(q_c+.5*(1.+u)*dq,k_v,v_v)-
                     apply(q_c+.5*(1.+u)*dq,k_c,v_c))
               for u,w in zip(pts,weights))


def probe_matrix(teacher_prob,signs):
    """p [T,D], independent signs [P,T,D], one projection per probe.
    The squared norm estimates sum_t d_t^T Fisher(p_t) d_t / (2*T).
    """
    p=np.asarray(teacher_prob,dtype=float)
    a=np.asarray(signs,dtype=float)*np.sqrt(p)[None]
    assert a.shape[1:]==p.shape and np.allclose(p.sum(-1),1)
    return ((a-a.sum(-1,keepdims=True)*p[None])/np.sqrt(2*len(p)*len(a))).reshape(len(a),-1)


def path_projection(adjoint,alpha,delta):
    """One reader: adjoint [P,...,D], alpha [...,1], delta [...,D].
    Adjoint is d(W z_c)/d(o_r), before the output projection. Sum across readers.
    """
    a=np.asarray(adjoint)
    assert a.shape[1:]==delta.shape and alpha.shape==delta.shape[:-1]+(1,)
    return a.reshape(len(a),-1) @ (alpha*delta).reshape(-1)


def cross_terms(anchor,du,dv,h):
    """Exact algebra for the surrogate. Last axis is projected output.
    Returns no-path term, additional term, total. Broadcast leading dimensions.
    """
    dot=lambda x,y:np.sum(x*y,axis=-1)
    base=2*dot(du,dv)
    path=2*dot(anchor+du+dv,h)+dot(h,h)
    return base,path,base+path


def star_costs(anchor,delta,center,paths=None):
    """Mean projected squared loss about a compressed anchor. No true labels.

    anchor [n,P], delta[s] [n,actions_s,P], paths[s] [n,actions_s,actions_center,P].
    n episodes here get equal weights. Aggregate by parent first for unbalanced data.
    Return signed changes, excluding the constant anchor loss. For a large model
    accumulate these arrays by episode rather than stacking all activations.
    """
    paths={} if paths is None else paths
    a=np.asarray(anchor,dtype=np.float64)
    if a.ndim!=2:
        raise ValueError("anchor needs two dimensions")
    v=np.asarray(delta[center],dtype=np.float64)[:,None,:,:]
    unary,edges=[],{}
    for s,row in enumerate(delta):
        d=np.asarray(row,dtype=np.float64)
        if d.ndim!=3 or d.shape[::2]!=a.shape:
            raise ValueError("incompatible delta")
        unary.append(np.mean(np.sum(d*(d+2*a[:,None,:]),axis=-1),axis=0))
        if s==center:
            continue
        du=d[:,:,None,:]
        h=np.asarray(paths[s],dtype=np.float64) if s in paths else 0.
        if s in paths and h.shape!=(len(a),d.shape[1],v.shape[2],a.shape[1]):
            raise ValueError("incompatible path term")
        edges[s]=cross_terms(a[:,None,None,:],du,v,h)[2].mean(axis=0)
    return unary,edges


def self_test():
    # Exact average over all signs for two positions and two logits.
    from itertools import product
    rng=np.random.default_rng(10921)
    p=softmax(rng.normal(size=(2,2)))
    z=rng.normal(size=p.shape)
    signs=np.array(list(product([-1,1],repeat=4))).reshape(-1,2,2)
    w=probe_matrix(p,signs)
    np.testing.assert_allclose(w@np.repeat([1.,3.],2),0.,atol=1e-14)
    exact=sum(x@(np.diag(y)-np.outer(y,y))@x for x,y in zip(z,p))/(2*len(p))
    np.testing.assert_allclose(np.sum((w@z.ravel())**2),exact,atol=1e-14)
    for _ in range(150):
        anchor,du,dv,h=rng.normal(size=(4,8))
        base,path,mixed=cross_terms(anchor,du,dv,h)
        norm=lambda x:x@x
        direct=norm(anchor+du+dv+h)-norm(anchor+du)-norm(anchor+dv)+norm(anchor)
        np.testing.assert_allclose(mixed,direct,atol=1e-12)
        assert cross_terms(anchor,du,dv,np.zeros_like(h))[1]==0.
    qu,qc=rng.normal(size=(2,2,3,4))
    kv,vv,kc,vc=rng.normal(size=(4,2,5,4))
    dh=image_mixed(qu,qc,kv,vv,kc,vc,.5)
    np.testing.assert_allclose(image_mixed(qc,qc,kv,vv,kc,vc,.5),0.)
    np.testing.assert_allclose(image_mixed(qu,qc,kc,vc,kc,vc,.5),0.)
    j=rng.normal(size=(4,dh.size))
    g=(w@j).reshape((len(w),)+dh.shape)
    alpha=rng.uniform(size=dh.shape[:-1]+(1,))
    np.testing.assert_allclose(path_projection(g,alpha,dh),w@(j@(alpha*dh).ravel()),atol=1e-12)
    for _ in range(12):
        u,c=rng.normal(size=(2,4))
        k1,v1,k0,v0=rng.normal(size=(4,7,4))
        actual=image_mixed(u,c,k1,v1,k0,v0,.5)
        np.testing.assert_allclose(actual,mixed_integral_1d_query(u,c,k1,v1,k0,v0,.5),atol=1e-12)
        # Shared position-independent shifts cancel for this conditional read.
        np.testing.assert_allclose(image_mixed(u,c,k0+1.,v0-2.,k0,v0,.5),0.,atol=1e-12)
    print("PASS: 12 integrated covariance checks plus shift controls.")
    # Toy scalar softmax read, fixed q alternatives crossed with two memory gaps.
    # The physical price is declared equal in the toy; this is not a real codec.
    f=lambda q,k:1/(1+np.exp(-q*k))
    y=f(1.,1.)
    for qu,kv,wrong in [(1.,1.4,True),(1.5,1.6,False)]:
        mc,mu,mv,muv=[f(q,k) for q,k in [(.5,.6),(qu,.6),(.5,kv),(qu,kv)]]
        loss=lambda m:(m-y)**2
        a,ds,dS=mc-y,mu-mc,mv-mc
        delta=mixed_read(muv,mu,mv,mc)
        base,path,total=cross_terms(*(np.array([i]) for i in [a,ds,dS,delta]))
        d0=loss(mu)-loss(mc)
        d1=loss(muv)-loss(mv)
        assert d0<0<d1 and np.isclose(d0+total,d1)
        assert bool(d0+base<0)==wrong
        print("Toy signed gaps",d0,d1,"no-path prediction",d0+base,
              "with path",d0+total)
    # Cross-check the projected cost tables for the two-source case.
    a=rng.normal(size=(5,8))
    dz=[rng.normal(size=(5,b,8)) for b in (4,3)]
    for x in dz:
        x[:,0,:]=0.
    hp=rng.normal(size=(5,4,3,8))
    hp[:,0]=0.
    hp[:,:,0]=0.
    for paths in [{0:hp},{}]:
        u,e=star_costs(a,dz,1,paths)
        for i,j in product(range(4),range(3)):
            pred=u[0][i]+u[1][j]+e[0][i,j]
            z=a+dz[0][:,i]+dz[1][:,j]+(hp[:,i,j] if paths else 0.)
            np.testing.assert_allclose(pred,np.mean(np.sum(z*z-a*a,axis=1)),atol=1e-12)
    print("PASS: Fisher scaling, 150 interaction identities, replay, two toy reversals, signed cost tables.")
    print("Both examples are synthetic. No real model or codec was evaluated.")


if __name__=="__main__":
    self_test()
