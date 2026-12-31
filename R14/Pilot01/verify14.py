"""Single held-out layer, independent NumPy FP64 evaluation of frozen R14 fits.

No fitting, loading, model access or global state. Inputs may be views of
tensors; they are never mutated. P1/P2/P3 remain separate individual draws.
"""
import numpy as np

_EST = ("K", "KN", "S", "F", "P1", "P2", "P3", "M")
_EN = ("K", "S", "F", "P1", "P2", "P3", "M")
_VIEWS = _EN[1:]
_PAIRS = (("S", "S"), ("S", "F"), ("F", "S"), ("F", "F"),
          ("S", "P1"), ("S", "P2"), ("S", "P3"), ("S", "M"),
          ("F", "P1"), ("F", "P2"), ("F", "P3"), ("F", "M"),
          ("P1", "F"), ("P2", "F"), ("P3", "F"), ("M", "F"))


def _array(x, shape, name):
    val = np.asarray(x, dtype=np.float64)
    if val.shape != shape or not np.isfinite(val).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {val.shape}")
    return val


def _soft(z, live):
    """Visible probabilities and log probabilities, including empty support."""
    if not z.shape[-1]:
        return z.copy(), z.copy()
    x = np.where(live, z, -np.inf)
    # In an empty head the normalizer is set to one and both outputs to zero.
    any_live = live.any(axis=-1, keepdims=True)
    x -= np.where(any_live, np.max(x, axis=-1, keepdims=True), 0.)
    q = np.exp(x)
    den = np.where(any_live, q.sum(axis=-1, keepdims=True), 1.)
    return q / den, np.where(live, x - np.log(den), 0.)


def _center(x, live, count):
    return np.where(live, x - np.where(live, x, 0.).sum(-1, keepdims=True) / count, 0.)


def _orth(k, zc, live, count):
    """Remove the constant and temperature directions before norm matching."""
    c = _center(k, live, count)
    norm2 = (zc * zc).sum(-1, keepdims=True)
    zlen = np.sqrt(norm2)
    scale = (c * zc).sum(-1, keepdims=True) / np.where(norm2 > 0., norm2, 1.)
    out = c - scale * zc
    clen = np.linalg.norm(c, axis=-1, keepdims=True)
    olen = np.linalg.norm(out, axis=-1, keepdims=True)
    use = ((count > 2) & (zlen > 1.e-12)
           & (olen > 1.e-10 * np.maximum(zlen, clen)))
    return out * np.divide(zlen, olen, where=use, out=np.zeros_like(zlen))


def _features(zc, X, live, count, kv, width):
    h, n = zc.shape
    heads = zc.reshape(kv, h // kv, n)
    out = {}
    for name in _EN:
        x = _array(X[name], (kv, n, width), "X[" + name + "]")
        # Small KV-head batches. No N x N affinity matrix.
        rows = (heads @ x) @ x.swapaxes(1, 2)
        rows -= heads * np.einsum("ijk,ijk->ij", x, x)[:, None, :]
        out[name] = _orth(rows.reshape(h, n), zc, live, count)
    neighbours = np.zeros_like(zc)
    degree = np.zeros_like(zc)
    neighbours[:, 1:] += zc[:, :-1]
    neighbours[:, :-1] += zc[:, 1:]
    degree[:, 1:] += live[:, :-1]
    degree[:, :-1] += live[:, 1:]
    out["KN"] = _orth(neighbours / np.maximum(degree, 1.), zc, live, count)
    return out


def _contexts(deltas, values, alpha):
    """Map [actions,H,N] to concatenated changes before output projection."""
    a, h, n = deltas.shape
    kv, _, dim = values.shape
    p = deltas.reshape(a, kv, h // kv, n).transpose(1, 0, 2, 3)
    rows = (p.reshape(kv, a * (h // kv), n) @ values)
    rows = rows.reshape(kv, a, h // kv, dim).transpose(1, 0, 2, 3).reshape(a, h, dim)
    return (rows * alpha[None, :, None]).reshape(a, h * dim)


def score(z, star, alpha, W, V, X, pars):
    """All local arms on one held-out state, using fixed inputs only.

    z and star are position-aligned logits [H,N]. V and X are supplied per
    physical KV head [kv,N,d]. X contains normalized rotated residuals.
    Query heads use consecutive groups on entry. W is [output_dim,H*d].
    """
    z = np.asarray(z, dtype=np.float64)
    star = np.asarray(star, dtype=np.float64)
    if z.ndim != 2 or not z.shape[0] or z.shape != star.shape:
        raise ValueError("logits must match [heads, positions]")
    h, n = z.shape
    live = np.isfinite(z)
    if (not np.array_equal(live, np.isfinite(star)) or
            not np.isneginf(z[~live]).all() or not np.isneginf(star[~live]).all()):
        raise ValueError("invalid or mismatched masks")
    alpha = _array(alpha, (h,), "alpha")
    if np.any(alpha < 0) or np.any(alpha > 1):
        raise ValueError("alpha outside [0,1]")
    kv, _, width = V["F"].shape
    if kv < 1 or width < 1 or h % kv:
        raise ValueError("invalid head grouping")
    W = np.asarray(W, dtype=np.float64)
    if W.ndim != 2 or W.shape[1] != h * width:
        raise ValueError("invalid output projection")
    beta = _array(pars["beta"], (h,), "beta")
    theta = _array(pars["theta"], (len(_EST), 2), "theta")
    b = float(pars["b"])
    head = _array(pars["head"], (h,), "head")
    bar = _array(pars["Ebar"], (len(_EN),), "Ebar")
    center = _array(pars["center"], bar.shape, "center")
    slope = _array(pars["slope"], bar.shape, "slope")
    s = float(pars["scale"])
    if (np.any(beta <= 0.) or not 0. <= b <= 1. or np.any(bar < 0.)
            or not 0. < s < np.inf or np.any(head < 0.) or np.any(head > 1.)):
        raise ValueError("invalid layer parameters")
    n_heads = max(int(np.sum(live.any(axis=1))), 1)
    count = np.maximum(live.sum(-1, keepdims=True), 1)
    zc = _center(z, live, count)
    features = _features(zc, X, live, count, kv, width)
    target, lt = _soft(star, live)
    base, l0 = _soft(z, live)
    scaled = z * beta[:, None]
    temp, l1 = _soft(scaled, live)
    d = temp - base

    def kl(lp):
        return float(np.sum(target * (lt - lp)) / n_heads)

    klpos = {"raw": kl(l0), "full": kl(l1)}
    delta = {}
    for name, (a, b2) in zip(_EST, theta):
        modifier = a * features["K"]
        if name != "K":
            modifier = modifier + b2 * features[name]
        p, lp = _soft(scaled + modifier, live)
        klpos["d" + name] = kl(lp)
        delta[name] = p - base

    # Project all required actions together to avoid scanning W for each arm.
    # Only the F rows below are used to score actual output losses.
    blocks = []
    keys = []
    for view in _VIEWS:
        values = _array(V[view], (kv, n, width), "V[" + view + "]")
        actions = {"temp": d}
        if view == "F":
            actions.update(target=target - base, head=head[:, None] * d)
            actions.update(delta)
        else:
            actions.update(S=delta["S"], F=delta["F"])
        blocks.append(_contexts(np.stack(list(actions.values())), values, alpha))
        keys.extend((view, key) for key in actions)
    changes = np.concatenate(blocks, axis=0) @ W.T
    if not np.isfinite(changes).all():
        raise FloatingPointError("nonfinite projected changes")
    projected = dict(zip(keys, changes))
    u = projected["F", "temp"]
    ref = projected["F", "target"]
    energies = {"K": float(np.sum((alpha[:, None] * d) ** 2))}
    for view in _VIEWS:
        step = projected[view, "temp"]
        energies[view] = float(step @ step)
    D = energies["F"]
    C = float(2. * (u @ ref))

    def loss(estimate):
        diff = estimate - ref
        return float((diff @ diff) / s)

    L = {"raw": loss(0.), "half": loss(.5 * u), "full": loss(u),
         "layer": loss(b * u), "head": loss(projected["F", "head"])}
    for name in _EST:
        L["d" + name] = loss(projected["F", name])
    steps = {}
    for e, view in _PAIRS:
        den = energies[view]
        if den <= 1.e-12 * s:
            t = b
        else:
            num = float(projected[view, e] @ projected[view, "temp"])
            t = float(np.clip(num / den, 0., 1.))
        steps[e + view] = t
    proxies = np.array([energies[name] for name in _EN])
    x = np.log1p(np.divide(proxies, bar, where=bar > 0., out=np.zeros_like(bar)))
    for name, t in zip(_EN, np.clip(b + slope * (x - center), 0., 1.)):
        steps["e" + name] = float(t)
    steps["oracle"] = float(np.clip(C / (2. * D), 0., 1.)) if D > 0. else 0.
    for name, t in steps.items():
        L[name] = loss(t * u)
    if not np.isfinite([*L.values(), *klpos.values(), *steps.values(), D, C]).all():
        raise FloatingPointError("nonfinite held-out diagnostic")
    return {"L": L, "KLpos": klpos, "t": steps, "D": D, "C": C}
