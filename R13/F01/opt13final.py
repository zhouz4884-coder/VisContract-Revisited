"""R13 finite hull solvers on already visible, low-ranked V2 rows.

Inputs end in D except VL (..., N, D), lengths and no_text (...,).
Only visible visual heads are accepted. Pad *after* the last visible row.
mLL is the uncentered conditional mean. y, lll and hhl are the three
same-query head outputs HHH, LLL and HHL. Pass zero t for no text.
All optimization, support and bound arithmetic is float64. Inputs must be
jointly consistent: rounded/re-encoded outputs need not be feasible anchors.
No network, weights, datasets or experiment state are opened here.
"""
from __future__ import annotations

import math

import torch

_D = torch.float64
_EPS = torch.finfo(_D).eps


def _sq(a):
    return a.square().sum(-1)


def _dot(a, b):
    return (a * b).sum(-1)


def _ratio(z, den, default=0.):
    defined = den > 0
    return torch.where(defined, z / torch.where(defined, den, 1.), default)


def _batch(y, t, mu, m, no_text):
    if y.ndim == 0 or not y.numel():
        raise ValueError("expected one or more non-empty heads")
    xy = tuple(v.expand_as(y).reshape(-1, y.size(-1)).double().contiguous()
               for v in (t, mu, m, y))
    mask = (no_text.to(device=y.device, dtype=torch.bool).expand(y.shape[:-1]).reshape(-1).contiguous()
            if torch.is_tensor(no_text) else bool(no_text))
    return (*xy, mask)


def _prepare(VL, y, lengths):
    if VL.shape[:-2] != y.shape[:-1] or VL.size(-1) != y.size(-1) or VL.size(-2) < 1:
        raise ValueError("need visible VL of shape (...,N,D) aligned to (...,D)")
    n = VL.size(-2)
    if lengths is not None:
        lengths = lengths.expand(y.shape[:-1]).reshape(-1).to(device=y.device, dtype=torch.int32).contiguous()
        # Asynchronous on CUDA. Never read beyond the allocation on invalid lengths.
        torch._assert_async(((lengths >= 1) & (lengths <= n)).all(), "invalid visual length")
    return VL.reshape(-1, n, y.size(-1)), lengths


def _s_torch(t, mu, m, y, no_text):
    # a in [0,1], c=a*b in [.5a,2a]. Test all edges and the plane.
    # Orthogonalize explicitly; the normal-equation determinant can cancel.
    h, r, z = m - mu, mu - t, y - t
    hh = _sq(h)
    one = torch.ones_like(hh)
    cap = _ratio(_dot(y - mu, h), hh, 1.).clamp(.5, 2.)
    point = mu + cap[:, None] * h
    best, a, c = _sq(point - y), one, cap
    if no_text is not True:
        t_ok = True if no_text is False else ~no_text
        proj = _ratio(_dot(r, h), hh)
        perp = r - proj[:, None] * h
        zproj = _ratio(_dot(z, h), hh)
        # Orthogonalize the target too. If the triangle is nearly collinear
        # the raw product z.perp can lose all its useful low bits.
        a0 = _ratio(_dot(z - zproj[:, None] * h, perp), _sq(perp)).clamp(0., 1.)
        c0 = zproj - a0 * proj
        for gain in (.5, 2., None):
            if gain is None:
                ai, ci = a0, c0.clamp(.5 * a0, 2. * a0)
            else:
                edge = r + gain * h
                ai = _ratio(_dot(z, edge), _sq(edge)).clamp(0., 1.)
                ci = gain * ai
            test = (1. - ai)[:, None] * t + ai[:, None] * mu + ci[:, None] * h
            err = _sq(test - y)
            ok = (err < best) & t_ok
            a, c, best = torch.where(ok, ai, a), torch.where(ok, ci, c), torch.where(ok, err, best)
            point = torch.where(ok[:, None], test, point)
    return dict(S=point, a=a, b=_ratio(c, a, 1.).clamp(.5, 2.), ES=best)


def _restore(data, y):
    return {k: v.reshape(y.shape if k in ('Q', 'S') else y.shape[:-1]) for k, v in data.items()}


def _fast(y, backend):
    if backend not in ('auto', 'torch', 'cuda'):
        raise ValueError("backend must be auto, torch or cuda")
    if backend == 'cuda' and not y.is_cuda:
        raise ValueError("cuda requires CUDA tensor inputs")
    return y.is_cuda and backend != 'torch' and y.size(-1) <= 1024


@torch.no_grad()
def s_project(t, mu, mLL, y, no_text=False, *, backend='auto'):
    """Exact S triangle/segment. a=0 has no identified b; report 1 then."""
    args = _batch(y, t, mu, mLL, no_text)
    if _fast(y, backend):
        import nv13final as opt13_cuda
        ans = opt13_cuda.s(*args)
    else:
        ans = _s_torch(*args)
    return _restore(ans, y)


def _refine(A, w, entering):
    """Slow independent face solve by SVD. At most D+1 necessary atoms."""
    idx = (w > 0).nonzero().flatten()
    if not (idx == entering).any():
        idx = torch.cat((idx, entering.reshape(1)))
    current = w[idx]
    while len(idx) > 1:
        face = A[idx]
        c = torch.linalg.lstsq((face[1:] - face[0]).T, -face[0], driver="gelsd").solution
        target = torch.cat(((1. - c.sum()).reshape(1), c))
        if target.min() >= -32 * _EPS:
            current = target.clamp_min(0)
            break
        neg = (target < 0).nonzero().flatten()
        ratio = current[neg] / (current[neg] - target[neg])
        gamma, j = ratio.min(0)
        current = (current + gamma * (target - current)).clamp_min(0)
        current[neg[j]] = 0
        keep = current > 0
        idx, current = idx[keep], current[keep]
    result = torch.zeros_like(w)
    result[idx] = current / current.sum()
    return result


def _q_cpu(VL, t, mu, y, lll, hhl, S, ES, no_text, lengths, rtol, limit):
    # Deliberately independent CPU solver. Start from one feasible atom
    # representing the best anchor; keep every true vertex available.
    dev = y.device
    VL, t, mu, y, lll, hhl, S, ES = [v.cpu() for v in (VL, t, mu, y, lll, hhl, S, ES)]
    if lengths is not None:
        lengths = lengths.cpu()
    if torch.is_tensor(no_text):
        no_text = no_text.cpu()
    B, N, D = VL.shape
    Q = torch.empty_like(y)
    lower, upper = torch.zeros_like(ES), torch.zeros_like(ES)
    degenerate = ES <= 1.e-12 * torch.maximum(_sq(y), _sq(lll)).clamp_min(1.)
    steps = torch.zeros(B, dtype=torch.int32)
    for i in range(B):
        n = int(lengths[i]) if lengths is not None else N
        prefix = (VL[i, :n].double() - mu[i]).cumsum(0) / torch.arange(1, n + 1, dtype=_D)[:, None]
        C = torch.cat((mu[i] + .5 * prefix, mu[i] + 2. * prefix))
        if not (no_text[i] if torch.is_tensor(no_text) else no_text):
            C = torch.cat((C, t[i:i + 1]))
        anchor = torch.stack((S[i], hhl[i], lll[i]))
        first = anchor[_sq(anchor - y[i]).argmin()]
        A = torch.cat((C, first[None])) - y[i]
        scale = max(1., float(_sq(C).max().sqrt()), float(_sq(y[i]).sqrt()))
        w = torch.zeros(A.size(0), dtype=_D)
        w[-1] = 1.
        err = w @ A
        for tick in range(limit + 1):
            steps[i] = tick
            U = _sq(err)
            mindot, enter = (A[:-1] @ err).min(0)
            if U > 0:
                sep = (mindot - 32 * _EPS * max(n, D) * scale * U.sqrt()).clamp_min(0.)
                lower[i] = torch.maximum(lower[i], sep.square() / U)
            if degenerate[i] or U - lower[i] <= rtol * ES[i] or tick == limit:
                break
            v = _refine(A, w, enter)
            trial = v @ A
            if _sq(trial) >= U:
                direction = A[enter] - err
                g = _ratio(-_dot(err, direction), _sq(direction)).clamp(0., 1.)
                v = (1 - g) * w
                v[enter] += g
                trial = v @ A
                if _sq(trial) >= U:
                    break
            w, err = v, trial
        Q[i], upper[i] = y[i] + err, U
    converged = ~degenerate & (upper - lower <= rtol * ES)
    result = dict(Q=Q, lower=lower, upper=upper, steps=steps, degenerate=degenerate, converged=converged)
    return {k: v.to(dev) for k, v in result.items()}


@torch.no_grad()
def q_project(VL, t, mu, mLL, y, lll, hhl, *, no_text=False, lengths=None,
              rtol=1.e-3, steps=256, backend='auto'):
    """Feasible Q projection and certificate. Skip degenerate heads in pooled tests.

    backend='auto' selects NVRTC on CUDA and Torch/SVD on CPU. Explicit
    backend='torch' selects the independent CPU fallback even for CUDA inputs.
    A CUDA build failure surfaces; it never silently changes the algorithm.
    """
    if not math.isfinite(rtol) or rtol <= 0 or not 0 <= steps <= 4096 or not isinstance(steps, int):
        raise ValueError("invalid Q relative tolerance or iteration budget")
    V, lengths = _prepare(VL, y, lengths)
    t, mu, mLL, yt, mask = _batch(y, t, mu, mLL, no_text)
    low, high = (v.reshape_as(yt).double().contiguous() for v in (lll, hhl))
    if _fast(y, backend):
        import nv13final as opt13_cuda
        out = opt13_cuda.s(t, mu, mLL, yt, mask)
        q = opt13_cuda.q(V, t, mu, yt, low, high, out['S'], out['ES'], mask, lengths, rtol, steps)
    else:
        out = _s_torch(t, mu, mLL, yt, mask)
        q = _q_cpu(V, t, mu, yt, low, high, out['S'], out['ES'], mask, lengths, rtol, steps)
    return _restore({**out, **q}, y)


@torch.no_grad()
def joint_bound(W, VL, t, mu, y, x, *, no_text=False, lengths=None):
    """Bounds for a *single* query after summing O-projected heads.

    W [out, H*D], y [H,D], x any Q-feasible [H,D] (S is allowed).
    The joint residual gives a single dual direction. No inference from a
    sum of individual head bounds. No output projection bias is needed.
    """
    if y.ndim != 2 or W.ndim != 2 or W.size(1) != y.numel() or x.shape != y.shape:
        raise ValueError("expected W[out,H*D] and one query of shape [H,D]")
    VL, lengths = _prepare(VL, y, lengths)
    t, mu, x, y, mask = _batch(y, t, mu, x, no_text)
    W = W.double()
    H, N, D = VL.shape
    residual = W @ (x - y).flatten()
    U = _sq(residual)
    pull = (W.T @ residual).reshape(H, D)
    # Calculate all prefix products from scalar cumulative sums.
    R = VL.double() - mu[:, None, :]
    j = torch.arange(1, N + 1, device=y.device, dtype=_D)
    dots = _dot(R, pull[:, None, :]).cumsum(-1) / j
    if lengths is not None:
        dots.masked_fill_(j > lengths[:, None], math.inf)
    p = dots.amin(-1)
    visual = _dot(mu - y, pull) + torch.minimum(.5 * p, 2. * p)
    if mask is not True:
        both = torch.minimum(visual, _dot(t - y, pull))
        support = both if mask is False else torch.where(mask, visual, both)
    else:
        support = visual
    # Conservative scale for rounding (incl. the W.T pullback). Bound
    # using componentwise absolute projections and every extreme point.
    if lengths is not None:
        R.masked_fill_((j > lengths[:, None])[..., None], 0.)
    env = mu.abs() + y.abs() + 2. * R.abs().amax(-2)
    if mask is not True:
        env = torch.maximum(env, t.abs() + y.abs() if mask is False
                            else torch.where(mask[:, None], 0., t.abs() + y.abs()))
    scale = (W.abs() @ env.flatten()).norm().clamp_min(1.)
    slack = 32. * _EPS * max(N, W.size(0), W.size(1)) * scale * U.sqrt()
    sep = (support.sum() - slack).clamp_min(0.)
    return dict(lower=_ratio(sep.square(), U), upper=U, support=support.sum(), slack=slack)
