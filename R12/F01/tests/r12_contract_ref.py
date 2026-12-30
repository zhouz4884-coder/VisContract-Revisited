"""R12 CPU contract tests. Synthetic data only. Python >=3.10, NumPy >=1.22."""
import numpy as np

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)

def paired_indices():
    a = np.random.default_rng(6123012).integers(0, 24, (50_000, 48), dtype=np.int64)
    a[:, 24:] += 24
    return a

def family(x, idx):
    # Rows in original DEV2 then DEV1 order. Never drop a column or a parent.
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 2 and x.shape[0] == 48 and np.isfinite(x).all()
    assert idx.shape == (50_000, 48) and idx.min() >= 0 and idx.max() < 48
    assert (idx[:, :24] < 24).all() and (idx[:, 24:] >= 24).all()
    mu = x.mean(0)
    z = np.concatenate([x[a].mean(1) for a in np.array_split(idx, 100)])
    sd = z.std(0, ddof=1)
    active = sd > 1e-12
    if active.any():
        stat = np.abs((z[:,active] - mu[active]) / sd[active]).max(1)
        q = np.quantile(stat, .95, method="linear")
    else:
        q = 0.
    w = np.where(active, q * sd, 0.)
    return dict(mean=mu, lo=mu-w, hi=mu+w, active=active, q=q,
                plain=np.quantile(z, [.025,.975], axis=0, method="linear"))

def fair(u):
    # [parent, layout(12,21), K_switch(0,1), V_switch(0,1)]
    u = np.asarray(u, dtype=np.float64)
    assert u.shape == (48,2,2,2) and np.isfinite(u).all()
    d = u[:,1] - u[:,0]
    g = u[:,:,1,1] - u[:,:,0,0]
    i = d[:,0,0] - d[:,1,1]
    close(i, g[:,0]-g[:,1])
    return np.column_stack([d[:,0,0],d[:,1,1],i,g[:,0],g[:,1],d[:,1,1]-d[:,1,0]])

def channel(u, y):
    # y axes are [parent, layout, mass(L,G), content(L,G)] at V on.
    close(u[:,:,0,1], y[:,:,0,0])
    close(u[:,:,1,1], y[:,:,1,1])
    a = .5*(y[:,:,1,0]-y[:,:,0,0]+y[:,:,1,1]-y[:,:,0,1])
    m = .5*(y[:,:,0,1]-y[:,:,0,0]+y[:,:,1,1]-y[:,:,1,0])
    pa, pm = a[:,0]-a[:,1], m[:,0]-m[:,1]
    d = u[:,1]-u[:,0]
    k = d[:,0,1]-d[:,1,1]
    close(pa+pm,k)
    close(fair(u)[:,2],d[:,0,0]-d[:,0,1]+pa+pm)
    return np.column_stack([k,pa,pm,pa-pm])

def status(technical, a, robust, mechanism, background, external,
           positive, unresolved, a22):
    # a, robust, mechanism, positive, unresolved: ordered G,Q bool pairs.
    # external: any verified FX support per §11, including RTN.
    if not technical:
        return "INVALID_PENDING_REPAIR", "UNASSESSABLE"
    if all(a) and all(robust) and any(mechanism) and background:
        strong = all(mechanism) and external and a22
        return "GO_CONFIRM", "STRONG_CANDIDATE" if strong else "SCOPED_CANDIDATE"
    if any(a) or any(positive) or any(mechanism) or background or external or any(unresolved):
        return "HOLD_SCOPED", "NOT_READY"
    return "STOP_CLAIM", "DO_NOT_PURSUE_CURRENT_CLAIM"

def test():
    r = np.random.default_rng(12012)
    f,t,l,g = r.normal(size=(4,73,59))
    def lp(z):
        return z - np.logaddexp.reduce(z,axis=-1,keepdims=True)
    def kl(x,z):
        return (np.exp(lp(x))*(lp(x)-lp(z))).sum(-1)
    close(kl(f,l)-kl(f,g), kl(t,l)-kl(t,g)+
          ((np.exp(lp(t))-np.exp(lp(f)))*(l-g)).sum(-1))
    rows = r.normal(size=(17,32))
    rows -= rows.mean(0)
    code = np.sign(rows)
    h = code*(rows*code).mean(1,keepdims=True)
    p = np.exp(lp(r.normal(size=17)))
    ph = np.exp(lp(r.normal(size=17)))
    mu,txt = r.normal(size=(2,32))
    y = txt + .7*(mu-txt+p@rows)
    yk = txt + .4*(mu-txt+ph@rows)
    yh = txt + .4*(mu-txt+ph@h)
    d = .4*(ph@h)
    close(d@(y-yh+d)/(d@d)-1, (d@(yk-yh)+d@(y-yk))/(d@d))
    cross = h@(rows-h).T
    close(cross.diagonal(),0.)
    np.fill_diagonal(cross,0.)
    v = p@h
    close(v@(p@rows)/(v@v)-1, (p@cross@p)/(v@v))
    u,v = y-txt,yh-txt
    beta = (v@v-u@u-(v-u)@(v-u))/(2*(u@u))
    close(beta,u@(v-u)/(u@u))
    e = v-u-beta*u
    close(e@e,(v-u)@(v-u)-beta**2*(u@u))
    gains = r.uniform(0,100,size=(48,2,2,2))
    grid = r.uniform(0,100,size=gains.shape)
    grid[:,:,0,0] = gains[:,:,0,1]
    grid[:,:,1,1] = gains[:,:,1,1]
    assert channel(gains,grid).shape == (48,4)
    a = fair(gains)
    close(fair(gains[:,::-1])[:,2],-a[:,2])
    demo = np.zeros_like(gains)
    demo[:,1] = 10
    demo[:,0,1,1] = 7
    close(fair(demo)[0], [10,3,7,7,0,-7])
    idx = paired_indices()
    stats = family(np.column_stack([a,a[:,0],np.ones(48)]),idx)
    close(stats['lo'][0],stats['lo'][6])
    assert not stats['active'][-1]
    try:
        family(a[:-1],idx)
    except AssertionError:
        pass
    else:
        raise AssertionError("missing parent was accepted")
    yes,no = (True,True),(False,False)
    assert status(False,yes,yes,yes,1,1,yes,yes,1)[0].startswith("INVALID")
    assert status(True,yes,yes,yes,1,1,yes,yes,1)[1] == "STRONG_CANDIDATE"
    assert status(True,yes,yes,yes,1,0,yes,yes,1)[1] == "SCOPED_CANDIDATE"
    assert status(True,no,no,no,0,0,no,yes,0)[0] == "HOLD_SCOPED"
    assert status(True,no,no,no,0,0,no,no,0)[0] == "STOP_CLAIM"
    print("PASS synthetic R12 identities, paired statistics and decision routing")

if __name__ == "__main__":
    test()
