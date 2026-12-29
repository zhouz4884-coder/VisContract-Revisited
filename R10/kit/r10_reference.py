#!/usr/bin/env python3
"""CPU reference for R10. Python>=3.9 + NumPy. No model execution.
--test is entirely synthetic. --r8-results reads only four named historical Low*.json files.
All outputs go to stdout. Run without -O. See R10_Goal.md for the actual GPU experiments.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ACTIONS = tuple(itertools.product(range(1, 6), repeat=2))


def lse(x):
    x = np.asarray(x, dtype=np.float64)
    if not (x.ndim == 1 and x.size and np.isfinite(x).all()):
        raise ValueError("pass a nonempty vector of visible, finite logits")
    m = x.max()
    return float(m + np.log(np.exp(x-m).sum()))


def prob(x):
    return np.exp(np.asarray(x, dtype=float) - lse(x))


def signed_delta(z, zh):
    """Only for the same query, text logits, support and mask."""
    z, zh = map(lambda t: np.asarray(t, dtype=float), (z, zh))
    assert z.shape == zh.shape
    p, e = prob(z), zh-z
    delta = lse(zh) - lse(z)
    m = float(p @ e)
    var = float(p @ (e-m)**2)
    kl = float(p @ ((z-lse(z))-(zh-lse(zh))))
    assert abs(delta-m-kl) < 2e-10 and kl > -2e-10
    return dict(delta=delta, mean=m, jensen=kl, var=var,
                remainder=delta-m-0.5*var,
                sharpness=float(p @ (z-lse(z))) + np.log(z.size))


def cross_read(z0, z1, t, values, i, j):
    """Use residual-free FP64 attention. i selects image mass, j content."""
    z = (np.asarray(z0, float), np.asarray(z1, float))
    t = np.asarray(t, float)
    values = np.asarray(values, float)
    n = z[0].size
    assert z[1].size == n and values.shape[0] == n+t.size
    alpha = np.exp(lse(z[i])-np.logaddexp(lse(z[i]), lse(t)))
    y = alpha*(prob(z[j]) @ values[:n]) + (1-alpha)*(prob(t) @ values[n:])
    # Independent implementation via a uniform shift of visible image logits.
    shift = lse(z[i]) - lse(z[j])
    ys = prob(np.r_[z[j]+shift, t]) @ values
    np.testing.assert_allclose(y, ys, rtol=1e-10, atol=1e-10)
    return y


def effects(UJ, UF):
    """Last two axes are [mass, content]. Retain all leading axes."""
    UJ, UF = np.asarray(UJ, float), np.asarray(UF, float)
    assert UJ.shape == UF.shape and UJ.shape[-2:] == (2, 2)
    assert np.isfinite(UJ).all() and np.isfinite(UF).all()
    D = UF-UJ
    a, b, c, d = D[..., 0, 0], D[..., 1, 0], D[..., 0, 1], D[..., 1, 1]
    ca, cm = (a-b+c-d)/2, (a-c+b-d)/2
    np.testing.assert_allclose(ca+cm, a-d, atol=1e-10)
    np.testing.assert_allclose(ca-cm, c-b, atol=1e-10)
    return dict(D=D, I=a-d, H=c-b, C_alpha=ca, C_m=cm, residual=d-b-c+a)


def dp(width, cap, curve, floor_sources=(), actions=ACTIONS):
    """One action per physical source. Exact total cost, signed unary risk.
    A real codec with headers/padding that depend on action needs its actual byte prices.
    """
    m = np.asarray(curve, float)
    assert m.shape == (len(width), len(actions)) and np.isfinite(m).all()
    assert all(w > 0 and int(w) == w for w in width)
    assert int(cap) == cap
    tab = {0:(0.0, ())}
    for s, w in enumerate(width):
        nxt = {}
        for j, (k,v) in enumerate(actions):
            if s in floor_sources and k < 2:
                continue
            for b,(obj,seq) in tab.items():
                cost = b+int(w)*(k+v)
                if cost > cap:
                    continue
                cand = (obj+float(m[s,j]), seq+((k,v),))
                if cost not in nxt or cand < nxt[cost]:
                    nxt[cost] = cand
        tab = nxt
    if cap not in tab:
        raise ValueError("infeasible capacity")
    obj, path = tab[cap]
    assert sum(w*sum(a) for w,a in zip(width,path)) == cap
    return obj, path


def paired_ci(diff, k=1, seed=6122811, repeats=50000):
    """diff[unique_parent, fixed_model]. Use a fixed model set. Not for pooling tasks."""
    v = np.asarray(diff, dtype=np.float64)
    if v.ndim != 2 or not v.size or not np.isfinite(v).all() or k < 1:
        raise ValueError("need complete paired rows, k>=1")
    y = v.mean(1)
    rng = np.random.default_rng(seed)
    boot = y[rng.integers(0, len(y), (repeats, len(y)))].mean(1)
    return np.r_[y.mean(), np.quantile(boot, [0.025/k, 1-0.025/k])]


def projections():
    # Image positions x and -x, one-bit signs u and -u. Same direction as a sign code.
    x = np.array([2., 1.])
    u = np.array([1., 1.])
    g0, g1 = (x @ u)/(u @ u), (x @ x)/(x @ u)
    out = {}
    for q in ([1.,0.], [0.,4.], [3.,2.]):
        ref = np.array([1.,-1.])*(q @ x)
        zh = lambda g: np.array([1.,-1.])*(g*(q @ u))
        d0 = signed_delta(ref, zh(g0))["delta"]
        d1 = signed_delta(ref, zh(g1))["delta"]
        out[str(q)] = [d0, d1]
    assert out["[1.0, 0.0]"][1] < 0 < out["[0.0, 4.0]"][0]
    assert out["[3.0, 2.0]"][0] < 0 < out["[3.0, 2.0]"][1]
    assert abs(signed_delta(ref, zh(0.4*g0+0.6*g1))["delta"]) < 1e-12
    return out


def self_test():
    rng = np.random.default_rng(6122811)
    for i in range(128):
        n, r = rng.integers(1,10,size=2)
        z = rng.normal(size=n)*8
        zh = z + rng.normal(size=n)*4
        t = rng.normal(size=r)*5
        v = rng.normal(size=(n+r, 4))
        a = signed_delta(z,zh)
        assert abs(a["delta"] - lse(np.log(prob(z))+zh-z)) < 1e-10
        for l,h in itertools.product((0,1), repeat=2):
            y = cross_read(z,zh,t,v,l,h)
            if l == h:
                np.testing.assert_allclose(y, prob(np.r_[(z,zh)[l],t])@v, atol=1e-10)
        x, u, q = rng.normal(size=(3,8))
        if x @ u < 0:
            u = -u
        co = (x @ u)/(np.linalg.norm(x)*np.linalg.norm(u))
        proj = (x @ u)/(x @ x)
        u_perp = u - proj*x
        for g, gamma in [((x@u)/(u@u),co**2), (np.linalg.norm(x)/np.linalg.norm(u),co),
                         ((x@x)/(x@u),1.)]:
            np.testing.assert_allclose(g*proj,gamma,rtol=1e-9,atol=1e-10)
            np.testing.assert_allclose(g*u,gamma*x+g*u_perp,rtol=1e-9,atol=1e-10)
            np.testing.assert_allclose((g*u_perp)@(g*u_perp),
                gamma**2*(x@x)*(1/co**2-1),rtol=1e-9,atol=1e-10)
        actions=((1,1),(1,2),(2,1),(2,2))
        prices=[1,2,1]
        floor=[1] if i%2 else []
        risk=rng.integers(-5,6,(3,4))
        cap=int(rng.integers(8,17))
        expected=[]
        for idx in itertools.product(range(4),repeat=3):
            path=tuple(actions[h] for h in idx)
            if any(path[s][0]<2 for s in floor) or sum(w*sum(b) for w,b in zip(prices,path))!=cap:
                continue
            expected.append((sum(risk[s,h] for s,h in enumerate(idx)),path))
        try:
            val=dp(prices,cap,risk,floor,actions)
        except ValueError:
            assert not expected
        else:
            assert val==min(expected)
    effects(rng.random((17,4,2,2))*100,rng.random((17,4,2,2))*100)
    # Both layouts gain the same amount. The main effects are large, interaction is zero.
    a=np.array([[10,10],[30,30]])
    assert effects(a,a+5)["I"]==0
    assert np.array_equal(paired_ci(np.zeros((48,4))),[0.,0.,0.])
    return dict(synthetic_trials=128, signed_LS_IP=projections(), status="CPU_TESTS_PASS")


def old_plans(root):
    result={}
    for tag in "BENM":
        path=root/f"Low{tag}.json"
        if path.is_symlink():
            raise ValueError("use a verified, regular R8 file")
        data=path.read_bytes()
        env=json.loads(data)["env"]
        assert env["key"]==tag and len(env["fit"]["cal"])==12
        price=env["prior"]["price"]
        assert all(w%min(price)==0 for w in price)
        width=[x//min(price) for x in price]
        global_sources=env["prior"]["sources"]["global"]
        cost=env["fit"]["risks"]["joint_rate"]
        _, check=dp(width, 4*sum(width),cost)
        assert [list(x) for x in check]==env["fit"]["layouts"]["joint_rate"]
        ans={"input_sha256":hashlib.sha256(data).hexdigest(), "global":global_sources}
        for b in (1.25,1.5):
            cap=2*b*sum(width)
            J=dp(width,cap,cost)[1]
            F=dp(width,cap,cost,global_sources)[1]
            delta={s:width[s]*(sum(F[s])-sum(J[s])) for s in range(len(width)) if F[s]!=J[s]}
            assert sum(delta.values())==0
            ans[str(b)]=dict(cap=int(cap),J=J,F=F,delta_units=delta,
                R=[s for s in global_sources if J[s][0]==1 and F[s][0]>=2])
        result[tag]=ans
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("do not use python -O")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--r8-results",type=Path)
    args=parser.parse_args()
    ret={"scope":"Offline only. No new model output, no R9 archives decoded."}
    if args.test:
        ret["test"]=self_test()
    if args.r8_results:
        ret["historical_layouts"]=old_plans(args.r8_results)
    if len(ret)<2:
        parser.error("specify --test or --r8-results")
    print(json.dumps(ret,indent=2,allow_nan=False))
