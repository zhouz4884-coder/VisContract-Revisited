"""FP64 training on ONE training fold of R14-Pilot (§§4.2, 5.1, 6.2).

The caller selects training parents before constructing any input. No global
cache: a new call consumes only its inputs. An unavailable visual row has
z=-inf, pstar=0 and zero features. All other tensors must be finite.
"""
import torch

_F64 = torch.float64
_GATE = 1.e-7


def _inputs(*xs):
    if not all(isinstance(x, torch.Tensor) and x.dtype == _F64
               and x.device == xs[0].device for x in xs):
        raise TypeError("expected same-device torch.float64 tensors")


def _require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def _aligned(z, p):
    _inputs(z, p)
    if z.ndim != 3 or z.shape != p.shape or min(z.shape[:2]) < 1:
        raise ValueError("expected z,pstar [training parents, heads, positions]")
    valid = ~torch.isneginf(z)
    live = valid.any(-1)
    ok = (torch.isfinite(z.masked_fill(~valid, 0)).all()
          & (p >= 0).all() & (p.masked_fill(valid, 0) == 0).all()
          & ((p.sum(-1) - live.to(_F64)).abs() <= 1.e-10).all())
    _require(ok, "invalid teacher probabilities, logits or padding")
    if z.shape[-1] == 0:
        return z, valid, live
    # Empty heads are made finite for softmax and give zero gradient.
    clean = z.masked_fill(~live[..., None], 0.)
    return clean - clean.amax(-1, keepdim=True), valid, live


@torch.no_grad()
def beta(z, pstar):
    """Per-head inverse temperatures. Aligned positional KL, 64 bisections."""
    logits, valid, _ = _aligned(z, pstar)
    if not z.shape[-1]:
        return z.new_ones(z.shape[1])
    # Center only the derivative factor. Never order either input by value.
    factor = logits.masked_fill(~valid, 0.)
    avg = factor.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
    factor = (factor - avg).masked_fill_(~valid, 0.)

    def derivative(t):
        p = torch.softmax(logits * t[None, :, None], dim=-1)
        return ((p - pstar) * factor).sum((0, 2))

    one = z.new_ones(z.shape[1])
    lo, hi = one * .5, one * 2.
    gl, gh, g1 = derivative(lo), derivative(hi), derivative(one)
    for _ in range(64):
        mid = (lo + hi) * .5
        positive = derivative(mid) > 0
        hi = torch.where(positive, mid, hi)
        lo = torch.where(positive, lo, mid)
    out = torch.where(gl >= 0, .5, torch.where(gh <= 0, 2., .5 * (lo + hi)))
    return torch.where(g1 == 0, one, out)


def _newton_box2(theta, grad, aa, ab, bb):
    """Exact minimum of each 2-D Newton quadratic on the box.

    The minimum is interior or on one of four edges (including corners).
    aa,ab,bb are the entries of the regularized Hessian per view.
    """
    gx, gy = grad.unbind(-1)
    det = aa * bb - ab.square()
    # Positive with ridge. A rounded singular determinant falls back to
    # the gradient step and the four exact edge candidates.
    safe = torch.where(det > 0, det, torch.ones_like(det))
    dx = torch.where(det > 0, (ab * gy - bb * gx) / safe, -gx / (aa + bb))
    dy = torch.where(det > 0, (ab * gx - aa * gy) / safe, -gy / (aa + bb))
    lx, ly = (-1. - theta).unbind(-1)
    ux, uy = (1. - theta).unbind(-1)
    x = torch.stack((dx, lx, ux, -(gx + ab * ly) / aa, -(gx + ab * uy) / aa), dim=1)
    y = torch.stack((dy, -(gy + ab * lx) / bb, -(gy + ab * ux) / bb, ly, uy), dim=1)
    x = x.clamp(lx[:, None], ux[:, None])
    y = y.clamp(ly[:, None], uy[:, None])
    q = ((gx[:, None] + .5 * aa[:, None] * x + ab[:, None] * y) * x
         + (gy[:, None] + .5 * bb[:, None] * y) * y)
    idx = q.argmin(dim=1, keepdim=True)
    return torch.cat((x.gather(1, idx), y.gather(1, idx)), dim=1)


@torch.no_grad()
def addr(z, pstar, beta, gk, gv):
    """Fit all A views together, two shared coefficients per layer per view.

    Inputs z,pstar,gk [n,H,N], beta [H], gv [A,n,H,N]. Use gv=0 for
    the K-only view. The .005 penalty is outside the mean over heads/pages.
    """
    logits, valid, live = _aligned(z, pstar)
    _inputs(z, beta, gk, gv)
    if (beta.shape != (z.shape[1],) or gk.shape != z.shape or gv.ndim != 4
            or gv.shape[1:] != z.shape or gv.shape[0] == 0):
        raise ValueError("incorrect beta, gk or gv shape")
    _require((((beta >= .5) & (beta <= 2.)).all() & torch.isfinite(gk).all()
              & torch.isfinite(gv).all()), "invalid beta or feature")
    theta = z.new_zeros((gv.shape[0], 2))
    if not z.shape[-1]:
        return theta, {"converged": True, "iterations": 0, "projected_grad_inf": 0.,
                       "backtracks": 0}
    base = logits * beta[None, :, None]
    k = gk.masked_fill(~valid, 0)
    v = gv.masked_fill(~valid[None], 0)
    inv_count = live.sum().clamp_min(1).to(_F64).reciprocal()
    axes = (1, 2, 3)
    # The line search and Hessian share log probabilities. Expanding along
    # the view dimension only, all memory is linear in the visual length.
    def evaluate(t):
        s = torch.addcmul(base[None], k[None], t[:, 0, None, None, None])
        s.addcmul_(v, t[:, 1, None, None, None])
        lp = torch.log_softmax(s, dim=-1)
        loss = -(lp.masked_fill(~valid[None], 0.) * pstar[None]).sum(axes)
        loss = loss * inv_count + .005 * t.square().sum(1)
        return lp, loss

    def differential(t, lp):
        q = lp.exp()
        diff = q - pstar[None]
        grad = torch.stack(((diff * k).sum(axes), (diff * v).sum(axes)), dim=-1)
        grad = grad * inv_count + .01 * t
        # Central moments avoid cancellation on nearly saturated softmax.
        kc = k - (q * k).sum(-1, keepdim=True)
        vc = v - (q * v).sum(-1, keepdim=True)
        ka = q * kc
        aa = (ka * kc).sum(axes) * inv_count + .01
        ab = (ka * vc).sum(axes) * inv_count
        bb = (q * vc.square()).sum(axes) * inv_count + .01
        return grad, aa, ab, bb

    lp, loss = evaluate(theta)
    backtracks = 0
    for it in range(81):
        grad, aa, ab, bb = differential(theta, lp)
        pg = (theta - (theta - grad).clamp(-1., 1.)).abs().amax(1)
        worst = float(pg.max())
        if not worst >= 0 or worst == float("inf"):
            raise RuntimeError("nonfinite ADDR derivatives")
        if worst <= 1.e-11 or it == 80:
            break
        delta = _newton_box2(theta, grad, aa, ab, bb)
        delta = torch.where((pg > 1.e-11)[:, None], delta, 0.)
        directional = (grad * delta).sum(1)
        # Independent Armijo searches: already accepted views stay fixed.
        rounding = 32. * torch.finfo(_F64).eps * (1. + loss.abs())
        length = torch.ones_like(loss)
        for j in range(61):
            trial = (theta + length[:, None] * delta).clamp(-1., 1.)
            lp_new, obj = evaluate(trial)
            good = obj <= loss + 1.e-4 * length * directional + rounding
            if bool(good.all()):
                break
            length = torch.where(good, length, length * .5)
        else:
            raise RuntimeError("ADDR line search failed")
        backtracks += j
        theta, lp, loss = trial, lp_new, obj
    if worst > _GATE or not bool(torch.isfinite(loss).all()):
        raise RuntimeError(f"ADDR failed projected-gradient check: {worst}")
    return theta, {"converged": True, "iterations": it,
                   "projected_grad_inf": worst, "backtracks": backtracks}


def _ratio(num, den):
    active = den > 0
    return torch.where(active, num / torch.where(active, den, 1.), 0.)


@torch.no_grad()
def energy(C, D, E, s):
    """Train layer steps and a single pre-clipping slope per view (Goal §5.1).

    C,D [layers,parents] always refer to the real readout. E [L,n,V]
    is the proxy presented to each view. s [L] has the training fold's
    normalizers, with a floor of 1e-12 applied by the caller.
    """
    _inputs(C, D, E, s)
    if (C.ndim != 2 or not C.shape[1] or C.shape != D.shape or E.ndim != 3
            or E.shape[:2] != C.shape or s.shape != C.shape[:1]):
        raise ValueError("expected [L,n], [L,n], [L,n,V], [L]")
    _require(torch.isfinite(C).all() & torch.isfinite(D).all() & (D >= 0).all()
             & torch.isfinite(E).all() & (E >= 0).all() & torch.isfinite(s).all()
             & (s > 0).all(), "bad energy inputs")
    totals = D.sum(1)
    b = _ratio(C.sum(1), 2. * totals).clamp(0., 1.)
    bar = E.mean(1)
    x = torch.log1p(_ratio(E, bar[:, None, :]))
    center = _ratio((D[..., None] * x).sum(1), totals[:, None])
    r = x - center[:, None, :]
    dw = D / s[:, None]
    residual = (C - 2. * D * b[:, None]) / s[:, None]
    num = (r * residual[..., None]).sum((0, 1))
    den = 2. * (dw[..., None] * r.square()).sum((0, 1))
    slope = torch.where(den > 1.e-14 * dw.sum(), _ratio(num, den), 0.)
    out = {"b": b, "bar": bar, "center": center, "slope": slope}
    _require(torch.stack([torch.isfinite(t).all() for t in out.values()]).all(),
             "nonfinite fitted energy parameters")
    return out


@torch.no_grad()
def energy_apply(params, E):
    """Apply the frozen energy rule to proxies [L,V] only."""
    b, bar, center, slope = (params[k] for k in ("b", "bar", "center", "slope"))
    _inputs(E, b, bar, center, slope)
    if E.ndim != 2 or E.shape != bar.shape or center.shape != bar.shape or (
            b.shape != E.shape[:1] or slope.shape != E.shape[1:]):
        raise ValueError("expected held-out proxies [L,V]")
    _require(torch.isfinite(E).all() & (E >= 0).all(), "invalid held-out energy")
    return (b[:, None] + (torch.log1p(_ratio(E, bar)) - center) * slope).clamp(0., 1.)

def _nearest_equivalent(x, prior, null):
    """Project prior on {q in box : q - x in null(Gram)}.

    In orthonormal null coordinates the metric is Euclidean. Walk from
    the feasible origin to successive affine projections, adding blocking
    inequalities and releasing faces with negative multipliers.
    """
    if not null.numel():
        return x, 0
    target = null.T @ (prior - x)
    A = torch.cat((null, -null))
    rhs = torch.cat((1. - x, x))
    here = torch.zeros_like(target)
    active = torch.zeros_like(rhs, dtype=torch.bool)
    tol = 2.e-12
    for it in range(20 * x.numel() + 10):
        if active.any():
            rows = A[active]
            displacement = torch.linalg.lstsq(
                rows, rows @ target - rhs[active], driver="gelsd").solution
            trial = target - displacement
        else:
            trial = target
        violation = A @ trial - rhs
        hit = (violation > tol) & ~active
        if hit.any():
            travel = trial - here
            gap = (rhs - A @ here).clamp_min(0.)
            distance = torch.where(hit, gap / (A @ travel).clamp_min(tol / 2), torch.inf)
            step, j = distance.min(0)
            here = here + step.clamp_max(1.) * travel
            active[j] = True
            continue
        if active.any():
            multipliers = torch.linalg.lstsq(
                rows.T, target - trial, driver="gelsd").solution
            if multipliers.min() < -tol:
                j = active.nonzero().flatten()[multipliers.argmin()]
                active[j] = False
                here = trial
                continue
        if violation.max() > 5.e-10:
            raise RuntimeError("inconsistent null-space active constraints")
        return (x + null @ trial).clamp(0., 1.), it + 1
    raise RuntimeError("nearest-equivalent projection did not converge")


def _box_gram(G, y, prior):
    """Bounded least squares in Gram form. G is already symmetric, CPU fp64."""
    n = y.numel()
    vals, vec = torch.linalg.eigh(G)
    scale = float(vals.abs().max())
    if scale == 0:
        if y.ne(0).any():
            raise ValueError("a zero Gram must have zero cross terms")
        return prior, 0, 0, 0
    tol_rank = 8. * torch.finfo(_F64).eps * n
    if vals.min() < -scale * max(tol_rank, 1.e-12):
        raise ValueError("Gram matrix is not positive semidefinite")
    positive = vals > scale * tol_rank
    rank = int(positive.sum())
    null = vec[:, ~positive]
    # A small dense solve per face avoids repeatedly synchronizing accelerators.
    G, y = G / scale, y / scale
    state = torch.zeros(n, dtype=torch.int8)  # -1 lower, 0 free, +1 upper
    x = prior.clone()
    for it in range(20 * n + 10):
        free = state == 0
        if free.any():
            trial = x.clone()
            trial[free] = prior[free]
            sub = G[free]
            rhs = y[free] - sub @ trial
            ev, Q = torch.linalg.eigh(sub[:, free])
            use = ev > tol_rank
            P = Q[:, use]
            trial[free] += P @ ((P.T @ rhs) / ev[use])
            low = trial < -1.e-12
            high = trial > 1. + 1.e-12
            if (low | high).any():
                travel = trial - x
                times = torch.full_like(x, torch.inf)
                times[low] = -x[low] / travel[low]
                times[high] = (1. - x[high]) / travel[high]
                step, j = times.min(0)
                x = (x + step * travel).clamp(0., 1.)
                x[j] = 0. if low[j] else 1.
                state[j] = -1 if low[j] else 1
                continue
            x = trial.clamp(0., 1.)
        # Positive violation means the descent direction points into the box.
        violation = (G @ x - y) * state
        if violation.max() <= 2.e-12:
            x, nit = _nearest_equivalent(x, prior, null)
            return x, rank, it + 1, nit
        state[violation.argmax()] = 0
    raise RuntimeError("bounded Gram least-squares solve did not converge")


@torch.no_grad()
def head(Gram, y, b):
    """Joint per-head static fit. Gram and y are training MEANS divided by s_l.

    Given columns U_h and target a, inputs are mean(U.T @ U)/s_l and
    mean(U.T @ a)/s_l. Tie-break among minima by distance from b * ones.
    Only the tiny head-level sufficient statistics are transferred to CPU.
    """
    _inputs(Gram, y)
    if y.ndim != 1 or not y.numel() or Gram.shape != (y.numel(), y.numel()):
        raise ValueError("expected Gram [H,H] and y [H]")
    b = torch.as_tensor(b, dtype=_F64, device=y.device).reshape(1)
    packed = torch.cat((Gram.reshape(-1), y, b)).cpu()
    if not torch.isfinite(packed).all() or not (0. <= packed[-1] <= 1.):
        raise ValueError("nonfinite sufficient statistics or layer step outside box")
    G = packed[:Gram.numel()].view_as(Gram)
    cross = packed[Gram.numel():-1]
    if (G - G.T).abs().max() > 1.e-10 * (1. + G.abs().max()):
        raise ValueError("Gram is not symmetric")
    G = .5 * (G + G.T)
    prior = packed[-1].expand_as(cross)
    x, rank, it, nit = _box_gram(G, cross, prior)
    grad = 2. * (G @ x - cross)
    err = float((x - (x - grad).clamp(0., 1.)).abs().max())
    if not err <= _GATE:
        raise RuntimeError(f"HEAD failed projected-gradient check: {err}")
    return x.to(y.device), {"converged": True, "iterations": it,
                            "tie_iterations": nit, "rank": rank,
                            "projected_grad_inf": err}

