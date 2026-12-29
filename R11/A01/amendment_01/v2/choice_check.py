from math import exp, log1p
import numpy as np

EPS = 1e-10

def pair_score(risk, utility):
    """Compare lower risk with higher utility, with explicit numerical ties."""
    i, j = np.triu_indices(len(risk), 1)
    def sign(d):
        return np.where(abs(d) <= EPS, 0, np.sign(d))
    x, y = sign(risk[j]-risk[i]), sign(utility[i]-utility[j])
    c, d = int((x*y > 0).sum()), int((x*y < 0).sum())
    nx, ny = int((x != 0).sum()), int((y != 0).sum())
    return dict(n_pairs=len(i), concordant=c, discordant=d,
                risk_ties=int((x == 0).sum()), u_ties=int((y == 0).sum()),
                both_ties=int(((x == 0) & (y == 0)).sum()),
                coverage=(c+d)/len(i), accuracy=c/(c+d) if c+d else None,
                tau_b=(c-d)/(nx*ny)**.5 if nx*ny else None)

def menu_stats(u, v, b, c, w, z, move):
    a, y = u.mean(1), v.mean(1)
    s0, sc = float(np.ptp(a)), float(np.ptp(y))
    r0, rc = float(y.max()-w@y), float(y.max()-z@y)
    bound = sc * abs(w-z).sum()/2
    np.testing.assert_allclose(r0-rc, move.mean(), atol=EPS, rtol=0)
    if min(r0, rc) < -EPS or max(r0, rc) > sc+EPS or abs(move.mean()) > bound+EPS:
        raise AssertionError("inconsistent static menu")
    return dict(spread_raw=s0, spread_cal=sc, means_raw=a, means_cal=y,
                regret_w0_on_cal=r0, regret_wc_on_cal=rc, move_bound=float(bound),
                worst_change=float(y.min()-a.min()), best_change=float(y.max()-a.max()),
                raw_on_cal=pair_score(b,y), cal_on_cal=pair_score(c,y))

def menu_radius(raw, calibrated, boot_ids):
    """Within-cell descriptive radius. Reuse the original [50000,48] paired draws."""
    m = np.stack([raw, calibrated]).astype(float)
    idx = np.asarray(boot_ids)
    if (m.ndim != 3 or m.shape[1] < 2 or m.shape[2] != 48 or not np.isfinite(m).all()
        or idx.shape != (50000,48) or not np.issubdtype(idx.dtype, np.integer)
        or idx.min() < 0 or idx.max() >= 48):
        raise ValueError("use paired 0-based indices and complete [G,48] score tables")
    center = m.mean(2)
    out = []
    for lo in range(0,len(idx),512):
        err = m[:,:,idx[lo:lo+512]].mean(-1)-center[:,:,None]
        out.append(np.ptp(err,axis=1).max(axis=0))
    return float(np.quantile(np.concatenate(out),.95))

def bias_parts(error, weight, layer, head):
    """One cell, split and rule. Input signed probability error, not percentage points."""
    e, w = np.asarray(error, float), np.asarray(weight, float)
    ell, h = np.asarray(layer), np.asarray(head)
    if (e.ndim != 1 or not len(e) or any(x.shape != e.shape for x in (w,ell,h))
        or not np.isfinite([e,w]).all() or np.max(abs(e)) > 1 or min(w) < 0
        or not 0 < w.sum() < np.inf
        or any(not np.issubdtype(x.dtype, np.integer) or min(x) < 0 for x in (ell,h))):
        raise ValueError("unaligned geometry or invalid weights/IDs")
    take = w > 0
    e, w, ell, h = (x[take] for x in (e,w,ell,h))
    w = w/w.sum()
    def mean_at(keys):
        k = np.unique(keys, axis=0, return_inverse=True)[1].ravel()
        return (np.bincount(k,weights=w*e)/np.bincount(k,weights=w))[k]
    mu = w@e
    l, lh = mean_at(ell), mean_at(np.column_stack([ell,h]))
    mse = w@(e**2)
    parts = np.array([mu**2, w@((l-mu)**2), w@((lh-l)**2), w@((e-lh)**2)])
    np.testing.assert_allclose(parts.sum(), mse, atol=1e-12, rtol=1e-10)
    return dict(bias=mu, mae=w@abs(e), mse=mse, parts=parts,
                shares=parts/mse if mse > 0 else None)

def hybrid_probe(p0d, e0, ec, energy):
    """CAL only. Each vector is in fixed group order. Never pass corrected D or U."""
    p, a, c, h = [np.asarray(x,float) for x in (p0d,e0,ec,energy)]
    if (p.ndim != 1 or len(p) < 2 or any(x.shape != p.shape or not np.isfinite(x).all()
        for x in (p,a,c,h)) or min(a.min(),c.min(),h.min()) < 0):
        raise ValueError("bad CAL vectors")
    if np.any(a <= 1e-12*np.maximum(h,c)):
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        rho = c/a
        val = p*rho
    if not np.isfinite([rho,val]).all():
        return None
    return dict(ratio=rho, risk=val)

def supplement(p0, pc, raw, calibrated, *, ids, parent_ids):
    """One A150 cell, original order. Arrays are aligned by IDs before entry."""
    m = len(ids)
    if m < 2 or len(set(ids)) != m or len(set(parent_ids)) != 48 or len(parent_ids) != 48:
        raise ValueError("bad group or parent IDs")
    def checked(x, shape):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("shape, missing value or non-finite input")
        return x
    b = checked(p0, (m,))
    c = checked(pc, (m,))
    u = checked(raw, (m, 48))
    v = checked(calibrated, (m, 48))
    if min(u.min(), v.min()) < 0 or max(u.max(), v.max()) > 100:
        raise ValueError("U must be on [0,100]")
    def choose(x):
        w = (x - x.min() <= EPS).astype(float)
        return w / w.sum()
    w, z = choose(b), choose(c)
    move = (z-w) @ v
    before = (z-w) @ u
    change = (z-w) @ (v-u)
    np.testing.assert_allclose(move-before, change, atol=1e-10, rtol=0)
    fixed = w @ (v-u)
    np.testing.assert_allclose(z @ v - w @ u, fixed+move, atol=1e-10, rtol=0)
    i, j = np.where(((b[:, None]-b) > EPS) & ((c-c[:, None]) > EPS))
    return dict(**menu_stats(u, v, b, c, w, z, move), w0=w, wc=z, switched_mass=abs(w-z).sum()/2,
                fixed=fixed, move=move, before=before, change=change,
                vs_mean=z @ v-v.mean(axis=0), selected_u=z @ v,
                strict_pairs=np.column_stack((i, j)),
                pre=u[j]-u[i], post=v[i]-v[j])

def smoke():
    p = 1/(1+exp(-.75))
    kl = lambda a: log1p(exp(a))-log1p(exp(.75))-p*(a-.75)
    assert abs(kl(.75)) < 1e-14 and abs(kl(.5)-.007000652859055045) < 1e-14
    def run(b, c, u, v):
        mat = lambda y: np.repeat(np.array(y, float)[:, None], 48, axis=1)
        return supplement(b, c, mat(u), mat(v), ids=["i","j"], parent_ids=list(range(48)))
    a = run([2,1], [1,2], [62,70], [82,71])
    assert np.allclose(a["move"], 11) and np.allclose(a["before"], -8)
    assert np.allclose(a["fixed"], 1) and a["strict_pairs"].tolist() == [[0,1]]
    b = run([2,2], [2,2], [60,80], [70,84])
    assert not len(b["strict_pairs"]) and np.allclose(b["move"], 0)
    c = run([1,2], [1,2], [70,68], [80,72])
    assert c["switched_mass"] == 0 and np.allclose(c["fixed"], 10)
    d = run([2,1], [1,2], [70,68], [60,72])
    assert np.allclose(d["move"], -12) and np.all(d["pre"] < 0)
    assert a["spread_raw"] == 8 and a["spread_cal"] == 11
    assert a["regret_w0_on_cal"] == 11 and a["regret_wc_on_cal"] == 0
    assert a["move_bound"] == 11 and a["cal_on_cal"]["tau_b"] == 1
    assert b["cal_on_cal"]["tau_b"] is None and d["cal_on_cal"]["tau_b"] == -1
    assert c["move_bound"] == 0
    f = run([1,2], [2,1], [0,100], [62,62])
    assert f["spread_cal"] == 0 and f["cal_on_cal"]["accuracy"] is None
    mix = hybrid_probe([1,-1], [10,2], [9,3], [20,5])
    np.testing.assert_allclose(mix["risk"], [.9,-1.5])
    assert hybrid_probe([1,2], [0,2], [0,1], [1,1]) is None
    res = bias_parts([-.5,.5,0,1], [1,1,1,1], [0,0,1,1], [0,0,0,1])
    np.testing.assert_allclose(res["parts"], [.0625,.0625,.125,.125])
    assert bias_parts([0.], [1], [2], [4])["shares"] is None
    print("PASS: KL, switch, ties, spread, regret, ranking, bias and hybrid guards")

if __name__ == "__main__":
    smoke()
