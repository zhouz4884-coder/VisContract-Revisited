"""R14-Pilot, independent CPU reference. Python 3.10+, NumPy. No model, GPU or dataset access.
Run without arguments for synthetic checks, or add --sites PATH/TO/R13/F01/checks/sites.csv.gz
for the pinned exploratory LLH replay. In that replay even D needs a K2 donor.
Use --arms R13/F01/stats/arm_data.csv to inspect the separate historical U contrasts.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

SITES_SHA = "e9c15cd636236669e08ad266fab40cf640c87ea471b21e5dddafbd7c78f610a1"


def clip(t):
    return np.clip(t, 0.0, 1.0)


def safe_ratio(x, y):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return np.divide(x, y, out=np.zeros_like(x), where=y > 0)


def gain(c, d, t):
    return t * (c - d * t)


def step(c, d):
    return clip(safe_ratio(c, 2 * d))


def fit_energy(c, d, proxy, scale):
    """CAL train arrays [parent, layer]. scale [layer] fitted ONLY on CAL train.
    True c,d supervise all controls. proxy alone will be needed for inference.
    Layer intercepts and one shared slope, quadratic fit before final clipping.
    """
    c, d, proxy, scale = (np.asarray(a, float) for a in (c, d, proxy, scale))
    if c.ndim != 2 or c.shape != d.shape or d.shape != proxy.shape or scale.shape != c.shape[1:]:
        raise ValueError("expected paired arrays and one normalizer per layer")
    if not all(np.isfinite(a).all() for a in (c, d, proxy, scale)):
        raise ValueError("nonfinite input")
    if np.min(d) < 0 or np.min(proxy) < 0 or np.min(scale) <= 0:
        raise ValueError("invalid energies")
    base = step(c.sum(0), d.sum(0))
    mean = proxy.mean(0)
    x = np.log1p(safe_ratio(proxy, mean))
    center = safe_ratio((d * x).sum(0), d.sum(0))
    x = x - center
    num = np.sum(x * (c - 2 * d * base) / scale)
    den = 2 * np.sum(d * x**2 / scale)
    slope = float(num / den) if den > 1e-14 * np.sum(d / scale) else 0.0
    return base, mean, center, slope


def predict_energy(model, proxy):
    base, mean, center, slope = model
    return clip(base + slope * (np.log1p(safe_ratio(proxy, mean)) - center))


def bootstrap_pages(x):
    x = np.asarray(x, float)
    assert x.shape == (48,)
    ids = np.random.default_rng(6123012).integers(0, 24, (50000, 48), dtype=np.int64)
    ids[:,24:] += 24
    assert hashlib.sha256(ids.astype("<i8",copy=False).tobytes()).hexdigest() == (
        "daca8ecd2703010aabe8ba31d6fd9432143af6553898f50c1db32dbd5ad84374")
    return np.quantile(x[ids].mean(1), [.025, .975]).tolist()


def old_replay(path):
    """R13-site diagnostic. Uniform average of per-layer CAL-normalized gains.
    Site sign check uses the KL threshold. Regression uses ALL sites, including tiny steps.
    """
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SITES_SHA:
        raise ValueError("expected the pinned R13 sites.csv.gz")
    tags = dict(B=35, E=42, N=30, M=35, Q=28)
    samples = {(m, p): np.full((n, t, h, 6), np.nan)
               for m, h in tags.items() for p, n, t in [('cal', 12, 1), ('features', 48, 2)]}
    maxdiff = 0.0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a = samples[row["model"], row["phase"]]
            j, turn, layer = (int(row[k]) for k in ("j", "turn", "layer"))
            if not (0 <= j < len(a) and 1 <= turn <= a.shape[1] and 0 <= layer < a.shape[2]):
                raise ValueError("index out of expected range")
            cell = a[j, turn-1, layer]
            if np.isfinite(cell).any():
                raise ValueError("duplicate site")
            d = float(row["d2"])
            b = float(row["B_F"])
            loss0 = float(row["joint_BF_LLL"])
            maxdiff = max(maxdiff, abs(loss0-float(row["joint_BF_LLH"])-b))
            c22 = float(row["joint_HHH_LLL"])-float(row["joint_HHH_LLH"])+d
            cell[:] = b+d, d, float(row["bf_update2"]), float(row["KL_in"]), c22, loss0
    if not all(np.isfinite(x).all() for x in samples.values()) or maxdiff > 1e-9:
        raise ValueError("incomplete site panel or failed endpoint identity")
    out = {"sites_sha256": SITES_SHA, "max_endpoint_error": maxdiff, "by_model": {}}
    counts = np.zeros(4, dtype=int)
    for m in tags:
        cc, dc, energy, *_ = np.moveaxis(samples[m, 'cal'][:, 0], -1, 0)
        c, d, _, kl, c22, loss0 = np.moveaxis(samples[m, 'features'], -1, 0)
        ok = kl > 1e-10
        neg = c < -1e-10
        neg22 = c22 < -1e-10
        counts += np.array([np.sum(ok & a & b) for a,b in
                            ((neg,neg22), (neg,~neg22), (~neg,neg22), (~neg,~neg22))])
        scale = energy.mean(0)
        model = fit_energy(cc, dc, dc, scale)
        def page(t):
            return (gain(c, d, t)/scale).mean((1,2))
        static = page(model[0])
        dynamic = page(predict_energy(model, d))
        oracle = page(step(c,d))
        full = page(1.0)
        avg0 = np.mean(loss0/scale)
        delta = dynamic-static
        # One unit of the following delta equals 1% of mean normalized BASELINE loss.
        scaled = (100/avg0)*delta
        out['by_model'][m] = dict(
            sites=int(c.size), conflicts=int(np.sum(ok & (c-d < -1e-10))),
            strict_reverse=int(np.sum(ok & neg)), slope=model[-1],
            static_pct_oracle=float(100*static.mean()/oracle.mean()),
            dynamic_pct_oracle=float(100*dynamic.mean()/oracle.mean()),
            full_pct_oracle=float(100*full.mean()/oracle.mean()),
            extra_pct_baseline=float(scaled.mean()),
            split_DEV2_DEV1=[float(x.mean()) for x in np.split(scaled,2)],
            parent_wins=int(np.sum(delta>0)), parent_losses=int(np.sum(delta<0)),
            extra_pct_oracle=float(100*delta.mean()/oracle.mean()),
            paired_interval_pct_baseline_fixed_scale=bootstrap_pages(scaled))
    out['negative_both_onlyBF_only22_neither'] = counts.tolist()
    return out


def old_arms(path):
    """Descriptive historical comparison, canonical tie rule only. Both interventions borrow data."""
    path = Path(path)
    expected = "1f00cf0a109f23117b15542892e34f88da371c918b04fb5683cda164afd78abb"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("expected pinned arm_data.csv")
    matrix = {m:{a:np.full(48,np.nan) for a in ("LLL","LLH","Q","21")} for m in "BENMQ"}
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            m, a, j = row["model"], row["arm"], int(row["j"])
            if a in matrix[m]:
                assert 0 <= j < 48 and np.isnan(matrix[m][a][j])
                matrix[m][a][j] = float(row["U"])
    delta, by_model = {}, {}
    for m, arms in matrix.items():
        assert all(np.isfinite(col).all() for col in arms.values())
        diff = arms["LLH"]-arms["Q"]
        delta[m] = diff
        by_model[m] = dict(mean_U={a:float(col.mean()) for a,col in arms.items()},
            LLH_minus_Q=float(diff.mean()), paired_interval=bootstrap_pages(diff),
            wins=int((diff>1e-10).sum()), losses=int((diff < -1e-10).sum()))
    d = delta["B"]-delta["Q"]
    return dict(arms_sha256=expected, by_model=by_model,
                B_minus_Qwen_interaction=float(d.mean()), paired_interval=bootstrap_pages(d))


def softmax(z):
    z = np.asarray(z, float)
    y = np.exp(z-z.max(axis=-1, keepdims=True))
    return y/y.sum(axis=-1, keepdims=True)


def fit_beta(pairs):
    """Pairs of one head's visible K1 logits and aligned teacher probabilities.
    All rows here are training rows, one per parent. Never sort the two arrays."""
    pairs = [(np.asarray(z, float), np.asarray(p, float)) for z,p in pairs]
    for z,p in pairs:
        if (z.ndim != 1 or p.shape != z.shape or not np.isfinite(z).all() or
                np.min(p) < 0 or not np.isclose(np.sum(p), 1, rtol=0, atol=1e-10)):
            raise ValueError("invalid aligned pair")
    if not any(np.ptp(z) > 0 for z,_ in pairs):
        return 1.
    def derivative(b):
        return sum((softmax(b*z)-p) @ (z-z.mean()) for z,p in pairs)
    if derivative(1.) == 0.:
        return 1.
    lo, hi = .5, 2.
    if derivative(lo) >= 0:
        return lo
    if derivative(hi) <= 0:
        return hi
    for _ in range(64):
        mid = (lo+hi)/2
        if derivative(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def orth_feature(z, x):
    """Single head. Off-diagonal kernel, centered and orthogonal to z.
    x = rotated residual rows before inverse rotation (no common mean). O(Nd)."""
    z = np.asarray(z, float)
    x = np.asarray(x, float)
    if x.ndim != 2 or z.shape != (len(x),):
        raise ValueError("expected z[N] and rows[N,d]")
    z = z-z.mean()
    if len(z) <= 2 or np.linalg.norm(z) <= 1e-12:
        return np.zeros_like(z)
    x = safe_ratio(x, np.linalg.norm(x, axis=1, keepdims=True))
    y = x @ (x.T @ z) - np.sum(x*x, axis=1)*z
    y = y-y.mean()
    r = y-z*((y@z)/(z@z))
    if np.linalg.norm(r) <= 1e-10*max(np.linalg.norm(z), np.linalg.norm(y)):
        return np.zeros_like(r)
    return r * (np.linalg.norm(z)/np.linalg.norm(r))


def displacement(a, alpha, v, w):
    """T_v a. a[H,N], alpha[H], v[H,N,dv] after KV-head expansion, w[out,H*dv]."""
    byhead = np.einsum("h,hn,hnd->hd", alpha, a, v)
    return w @ byhead.reshape(-1)


def projected_choice(u, target, fallback=0., energy_floor=0.):
    """Get both unconstrained projection and applied step. target=T_view (phat-p0)."""
    den = u @ u
    if den <= energy_floor:
        return None, float(fallback)
    z = float(u @ target / den)
    return z, float(clip(z))


def cross_check(u_s, u_f, r_s, r_f, true):
    """Vectors T_S d, T_F d, T_S rho, T_F rho, T_F (pstar-p0).
    Single fixed estimate, no change to the action. true is for scoring only."""
    zs, ts = projected_choice(u_s, r_s)
    zf, tf = projected_choice(u_f, r_f)
    if zs is None or zf is None:
        raise ValueError("degenerate action, report its fallback separately")
    def l2(x):
        return x @ x
    displacement_shift = (u_f @ (r_f-zs*u_f) - u_s @ (r_s-zs*u_s))/l2(u_f)
    proxy = l2(r_f-ts*u_f)-l2(r_f-tf*u_f)
    signed_change = 2*(tf-ts)*(u_f @ (true-r_f))
    actual = l2(true-ts*u_f)-l2(true-tf*u_f)
    direct_delta = l2(true-r_f)-l2(true-tf*u_f)
    h = r_f-tf*u_f
    np.testing.assert_allclose([zf-zs, actual, direct_delta],
                               [displacement_shift, proxy+signed_change, 2*h@(r_f-true)-l2(h)],
                               rtol=1e-9, atol=1e-10)
    assert proxy >= -1e-10
    return ts, tf, proxy, signed_change, actual, direct_delta


def self_test():
    rng = np.random.default_rng(1401)
    z = np.array([0., 2., -1., 1.])
    assert abs(fit_beta([(z,softmax(1.42*z))])-1.42) < 1e-12
    assert fit_beta([(z,softmax(-z))]) == .5
    assert abs(fit_beta([(np.sort(z),np.sort(softmax(-z)))])-1.) < 1e-12
    assert fit_beta([(np.zeros(3),np.ones(3)/3)]) == 1.
    d = np.exp(rng.normal(size=(12,8))*2)
    model = fit_energy(.74*d, d, d, np.ones(8))
    np.testing.assert_allclose(predict_energy(model,d), .37, atol=1e-12)
    assert projected_choice(np.zeros(2),np.ones(2),.3) == (None,.3)
    # Shared dense post-RoPE correction, finite compatible query set.
    q = rng.normal(size=(16,7))
    a = rng.normal(size=(31,7))
    a -= a.mean(0)
    np.testing.assert_allclose((a @ np.linalg.pinv(q)) @ q, a, atol=1e-11)
    q[:,1] = q[:,0]
    assert np.linalg.norm(a-a @ np.linalg.pinv(q) @ q) > 1e-6
    neg, pos, active = 0, 0, 0
    for _ in range(1000):
        n, h, m = 8, 3, 4
        gen = rng.normal
        w = gen(size=(9,h*m))
        alpha = rng.uniform(size=h)
        vs, vf = gen(size=(2,h,n,m))
        p0,p1,phat,pr = softmax(gen(size=(4,h,n)))
        def tr(x, v=vf):
            return displacement(x,alpha,v,w)
        direction, rho = p1-p0, phat-p0
        u, r = tr(direction), tr(rho)
        true = tr(pr-p0)
        us = tr(direction,vs)
        ts,tf,proxy,bias,actual,_ = cross_check(us,u,tr(rho,vs),r,true)
        if abs(ts-tf)>1e-9:
            active += 1
            pos += int(actual>0)
            neg += int(actual<0)
        np.testing.assert_allclose(cross_check(us,u,us,u,true)[:2], [1.,1.])
        np.testing.assert_allclose(cross_check(us,u,.3*us,.3*u,true)[:2], [.3,.3])
        c, energy = 2*true@u, u@u
        expected = (true-ts*u)@(true-ts*u) - (true-tf*u)@(true-tf*u)
        inc = (tf-ts)*(c-2*energy*ts)-energy*(tf-ts)**2
        np.testing.assert_allclose([expected, inc],[actual,actual],atol=1e-10)
        # Direct plug-in and probability mixture coincide at a common fixed state.
        t = rng.random()
        np.testing.assert_allclose(tr((1-t)*p0+t*p1),tr(p0)+t*u,atol=1e-10)
        # Gamma for additive actions. This check excludes changing queries.
        loss = lambda x: (true-x)@(true-x)
        gamma = loss(r)-loss(r+u)-loss(0)+loss(u)
        np.testing.assert_allclose(gamma,-2*(u@r),atol=1e-10)
        z = gen(size=n)
        x = gen(size=(n,m))
        g = orth_feature(z,x)
        np.testing.assert_allclose([g.sum(),g@z], [0.,0.], atol=1e-9)
        perm = rng.permutation(n)
        np.testing.assert_allclose(orth_feature(z[perm], x[perm]),g[perm],atol=1e-9)
        # Small dense check exclusively for this synthetic panel.
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        k = x@x.T
        np.fill_diagonal(k,0.)
        z -= z.mean()
        raw = k@z
        raw -= raw.mean()
        raw -= z*((raw@z)/(z@z))
        np.testing.assert_allclose(g,raw*np.linalg.norm(z)/np.linalg.norm(raw),atol=1e-9)
    assert neg > 0 and pos > 0
    return dict(random_trials=1000, changed_action=active, better=pos, worse=neg,
                note="synthetic algebra checks only, not model evidence")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=Path)
    parser.add_argument("--arms", type=Path)
    args = parser.parse_args()
    result = {"self_test": self_test()}
    if args.sites is not None:
        result["exploratory_R13_LLH"] = old_replay(args.sites)
    if args.arms is not None:
        result["exploratory_R13_task"] = old_arms(args.arms)
    print(json.dumps(result, indent=2, allow_nan=False))
