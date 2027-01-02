"""R17 prompt-end read diagnostics and interventions (review, sec. 4).

Matrix axes are *physical active rows*, i on the reader and j on the
writer. Never pool parents, readers or heads before the rank diagnostic.
Host-side functions use float64. Device edits preserve the live attention
layout and never require an answer token, label or predicted alignment.
"""
import math

import numpy as np


def _square(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 2 or x.shape[-1] < 2 or x.shape[-2] != x.shape[-1]:
        raise ValueError("expected [..., n, n] with n >= 2")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite cell in a complete crossing")
    return x


def alignment(matrix):
    """Mean diagonal minus mean off-diagonal, keeping all leading axes."""
    m = _square(matrix)
    diag = np.eye(m.shape[-1], dtype=bool)
    return m[..., diag].mean(-1) - m[..., ~diag].mean(-1)


def rank_diagnostic(matrix, noise_fro=0.0):
    """Per-matrix rank-one sensitivity for double-centered scores.

    noise_fro is a bound or sensitivity level for ||H error H||_F in
    score units. The numerical floor covers float64 cancellation here,
    not upstream BF16 or model variability. A measured replay gap is a
    sensitivity scale only. For error <= eps the conservative test uses
    |tr B| - sqrt(n-1)*eps > ||B||_F + eps. Undefined rho is NaN.
    """
    m = _square(matrix)
    n = m.shape[-1]
    t = m - m.mean(-1, keepdims=True)
    b = t - t.mean(-2, keepdims=True)
    tr = np.trace(b, axis1=-2, axis2=-1)
    fro = np.linalg.norm(b, axis=(-1, -2))
    scale = np.linalg.norm(m, axis=(-1, -2))
    noise = np.broadcast_to(np.asarray(noise_fro, np.float64), fro.shape)
    if not np.isfinite(noise).all() or (noise < 0).any():
        raise ValueError("expected nonnegative, finite Frobenius floor")
    eps = noise + 32 * n * np.finfo(np.float64).eps * scale
    valid = fro > eps
    rho = np.divide(tr, math.sqrt(n - 1) * fro,
                    out=np.full_like(fro, np.nan), where=valid)
    robust = (n > 2) & valid & (np.abs(tr) > fro + (1 + math.sqrt(n - 1)) * eps)
    return dict(A=alignment(m), trace_A=tr / (n - 1), fro=fro, floor=eps,
                valid=valid, rho=rho, rho2=rho ** 2, above_rank1=robust)


def _by_row(x):
    """Collapse [r,w,...] to [r,j,...] for w in lexicographic S3.

    The caller relabels writers so the focal entity always has index zero.
    Its physical rows are 0,0,1,2,1,2. Average raw responses, never q_live.
    """
    import torch
    return torch.stack((x[:, 0] + x[:, 1], x[:, 2] + x[:, 4],
                        x[:, 3] + x[:, 5]), dim=1) * .5


def _matrix(scores):
    return _by_row(scores).permute(0, 3, 2, 1)  # [r,h,i,j]


def _center(m):
    t = m - m.mean(-1, keepdim=True)
    return t - t.mean(-2, keepdim=True)


def _trace(m):
    return m.diagonal(dim1=-2, dim2=-1).sum(-1)


def _A(m):
    return (_trace(m) - m.sum((-1, -2)) / 3) / 2


def _fro(m):
    return m.square().sum((-1, -2)).sqrt()


def align(q0, qlive, k0, klive, anchor, scale):
    """One parent, one reader layer. Return device tensors [6,H].

    q0 and qlive: [6 reader permutations, 6 writers, 3 active rows, H,D].
    k0, klive and anchor: [6,6,H,D]. All vectors follow norm and RoPE,
    with K expanded to query heads. q0, k0 and anchor must be constant
    across writers. klive is the donor focal K. qlive is measured separately
    on each crossed prefix. Inspect invalid and the *_err fields before use.

    A_fixed, A_live, A_feedback are FP64 dot-product contrasts against
    the same visible anchor. Feedback is reference dependent. This is a
    local identity, not a causal attribution. The rank check concerns
    A_fixed's matrix separately per reader and head. Exclude rho_valid=False
    when aggregating rho. cast_proxy_fro includes rounding of scalar dots
    and scaling only; it is not a measurement of live-kernel replay error.
    """
    import torch
    if (q0.ndim != 5 or q0.shape[:3] != (6, 6, 3) or qlive.shape != q0.shape
            or min(q0.shape[-2:]) <= 0 or not isinstance(scale, (float, int))
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError("expected [6,6,3,H,D] queries and a positive scale")
    for x in (k0, klive, anchor):
        if x.shape != (6, 6, *q0.shape[-2:]):
            raise ValueError("expected [6,6,H,D] keys")
    if any(x.device != q0.device or not x.is_floating_point()
           for x in (q0, qlive, k0, klive, anchor)):
        raise ValueError("inputs must be floating point on one device")

    def invariant_error(x):
        return (x - x[:, :1]).abs().flatten(1, -3).amax((1, -1))

    q, live, k, donor, ref = (
        t.detach().double() for t in (q0, qlive, k0, klive, anchor))
    anchor_gap = (donor - ref).unsqueeze(2)
    def dot(a, b):
        return (a * b).sum(-1) * scale

    fixed = dot(q, anchor_gap)
    actual = dot(live, anchor_gap)
    feedback = dot(live - q, anchor_gap)
    m = _matrix(fixed)
    b = _center(m)
    a = _A(m)
    a_live = _A(_matrix(actual))
    a_feedback = _A(_matrix(feedback))
    # Invariance permits taking a single q0 per question. Check the
    # covariance and unordered-pair identities independently of the anchor.
    x, y = q[:, 0], _by_row(donor)
    cov = dot(x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)).sum(1) / 2
    pair = sum(dot(x[:, i] - x[:, j], y[:, i] - y[:, j])
               for i, j in ((0, 1), (0, 2), (1, 2))) / 6
    native = _A(_matrix(dot(q, (k - ref).unsqueeze(2))))
    residual = (actual - fixed - feedback).abs().amax((1, 2))

    def rounded(t):
        return (((q * t.unsqueeze(2)).sum(-1).to(q0.dtype)) * scale).double()

    proxy = _matrix(rounded(donor) - rounded(ref))
    cast = _fro(_center(proxy - m))
    fro, tr = _fro(b), _trace(b)
    floor = 96 * torch.finfo(torch.float64).eps * _fro(m)
    valid = fro > floor
    rho = torch.where(valid, tr / (math.sqrt(2) * fro), 0.)
    # The more conservative flag asks if a perturbation of cast-proxy
    # magnitude would still leave the trace beyond the rank-one bound.
    robust = valid & (tr.abs() > fro + (1 + math.sqrt(2)) * (floor + cast))
    out = dict(
        A_fixed=a, A_live=a_live, A_feedback=a_feedback,
        A_native=native, A_cast_proxy=_A(proxy), A_cov=cov, A_pair=pair,
        covariance_err=(a - cov).abs(), pair_err=(a - pair).abs(),
        trace_err=(a - tr / 2).abs(), decomposition_err=residual,
        A_decomposition_err=(a_live - a - a_feedback).abs(),
        q0_err=invariant_error(q), k0_err=invariant_error(k),
        anchor_err=invariant_error(ref),
        fro=fro, fp64_floor=floor, cast_proxy_fro=cast, rho=rho,
        rho2=rho.square(), rho_valid=valid, above_rank1=robust,
        rho_cast_valid=fro > floor + cast)
    nonfinite = ~torch.isfinite(torch.stack([v for v in out.values()
                                             if v.is_floating_point()])).all(0)
    out['invalid'] = nonfinite | (out['q0_err'] != 0) | (out['k0_err'] != 0) | (out['anchor_err'] != 0)
    return out


def patch(q, keys, vals, L, w, donorK, idx, group, scale, mode, heads,
          perm=None, source_heads=None):
    """Replace one focal attention score on the last question token.

    Input [B,H,1,D] q, [B,H,S,D] K/V after GQA expansion, [B,H,1,S]
    scaled masked logits L and native cast attention weights w, [B,H,D]
    alternative key. No dropout, score clipping or hidden candidate tokens.
    Supply the model's actual scale. The two full-shape native QK products
    keep biases in L unchanged and avoid a compressed BF16 dot kernel.

    heads are the edited heads. With source_heads, transfer their measured
    score changes, in order, to disjoint same-layer control heads. A perm
    indexes the query to use for the score *difference* only, leaving the
    recipient baseline in place. Each permutation must stay within the
    triplet from one reader/writer, with shared current and alternative K.

    free updates the full softmax. fixed redistributes native FP32 mass
    inside the six-digit group; all outside weights remain bitwise intact.
    For an unchanged focal score, keep the native weights in either mode.
    Return native head-output differences (accumulated in FP32 or FP64)
    [B,H,D] and per-example diagnostics [B]. Add to native before o_proj,
    then cast once to the native dtype. Check invalid and replay_err.
    """
    import torch
    if q.ndim != 4 or q.shape[2] != 1 or min(q.shape) <= 0 or keys.ndim != 4:
        raise ValueError("expected [B,H,1,D] queries and [B,H,S,D] keys")
    B, H, _, D = q.shape
    S = keys.shape[2]
    if (keys.shape != (B, H, S, D) or vals.shape != keys.shape
            or L.shape != (B, H, 1, S) or w.shape != L.shape
            or donorK.shape != (B, H, D)):
        raise ValueError("incompatible key, value, weight or logit shapes")
    if (not all(t.device == q.device and t.is_floating_point()
                for t in (q, keys, vals, L, w, donorK)) or q.dtype != keys.dtype
            or donorK.dtype != keys.dtype or vals.dtype != w.dtype):
        raise ValueError("device or native attention dtype mismatch")
    if mode not in ('free', 'fixed') or not math.isfinite(scale) or scale <= 0:
        raise ValueError("expected free/fixed mode and positive scale")
    group, heads = list(group), list(heads)
    src = heads if source_heads is None else list(source_heads)
    if (not heads or len(set(heads)) != len(heads) or len(src) != len(heads)
            or len(set(src)) != len(src) or min(src + heads) < 0
            or max(src + heads) >= H or (source_heads is not None and set(src) & set(heads))):
        raise ValueError("invalid, repeated or overlapping head set")
    if (len(group) != 6 or len(set(group)) != 6 or idx not in group
            or min(group) < 0 or max(group) >= S):
        raise ValueError("need six distinct digit positions including idx")
    if perm is not None and (perm.shape != (B,) or perm.dtype != torch.long
                             or perm.device != q.device or B % 3):
        raise ValueError("expected device-side LongTensor perm of triplets")

    acc = torch.float64 if w.dtype == torch.float64 else torch.float32
    def max_abs(t):
        return t.abs().reshape(B, -1).amax(-1)
    def norm(t):
        return t.reshape(B, -1).norm(dim=-1)
    def scores(queries, k):
        return ((queries @ k.transpose(-2, -1)) * scale)[:, :, 0, idx].to(acc)

    old = scores(q, keys)
    native = L[:, :, 0, idx].to(acc)
    alt = keys.clone()
    alt[:, :, idx] = donorK
    if perm is None:
        replacement = scores(q, alt)
        shift = replacement - old
        bad_perm = torch.zeros(B, device=q.device, dtype=torch.bool)
    else:
        swapped = q.index_select(0, perm)
        shift = scores(swapped, alt) - scores(swapped, keys)
        ids = torch.arange(B, device=q.device)
        bad_perm = ((ids // 3 != perm // 3)
                    | (perm.reshape(-1, 3).sort(-1).values.reshape(-1) != ids)
                    | keys[:, :, idx].ne(keys[:, :, idx].index_select(0, perm)).any((-1, -2))
                    | donorK.ne(donorK.index_select(0, perm)).any((-1, -2)))
    proposed = shift[:, src]
    edited = L.clone()
    updated = native[:, heads] + proposed
    if perm is None and source_heads is None:
        # Copy the donor score directly when no bias is present. Even in
        # FP32 an addition can otherwise lose a small donor score.
        updated = torch.where(native[:, heads] == old[:, heads], replacement[:, heads], updated)
    edited[:, heads, 0, idx] = updated.to(L.dtype)
    applied = edited[:, heads, 0, idx].to(acc) - native[:, heads]
    changed = (edited[..., idx] != L[..., idx]).unsqueeze(-1)

    p0 = L.softmax(-1, dtype=acc)
    replay_err = max_abs(p0.to(w.dtype).to(acc) - w.to(acc))
    mass = p0[..., group].sum(-1, keepdim=True)
    if mode == 'free':
        p1 = edited.softmax(-1, dtype=acc)
        w1 = torch.where(changed, p1.to(w.dtype), w)
        mass1 = p1[..., group].sum(-1, keepdim=True)
    else:
        inside = edited[..., group].softmax(-1, dtype=acc) * mass
        w1 = w.clone()
        w1[..., group] = torch.where(changed, inside.to(w.dtype), w[..., group])
        mass1 = torch.where(changed, inside.sum(-1, keepdim=True), mass)
    # Preserve the original full-shaped attention summation and cast points.
    base = (w @ vals).squeeze(2)
    new = (w1 @ vals).squeeze(2)
    delta = new.to(acc) - base.to(acc)
    diff = w1.to(acc) - w.to(acc)
    captured = L[..., group]
    hidden = ((captured <= -1.e4) | ~torch.isfinite(captured)).flatten(1).any(1)
    check = dict(
        replay_err=replay_err, bias_abs=max_abs(native - old),
        score_norm=norm(applied), source_norm=norm(proposed),
        score_cast_err=max_abs(applied - proposed),
        delta_norm=norm(delta), tv=diff.abs().flatten(1).sum(-1) / 2,
        mass0=mass[:, heads].flatten(1).sum(-1),
        mass1=mass1[:, heads].flatten(1).sum(-1),
        mass_err=max_abs(mass1 - mass),
        cast_mass_err=max_abs(diff[..., group].sum(-1)),
        changed_heads=changed.flatten(1).sum(-1),
        fixed=changed.new_full((B,), mode == 'fixed'),
        cast_eps=mass.new_full((B,), torch.finfo(w.dtype).eps))
    nonfinite = ~torch.isfinite(torch.stack([v for v in check.values()
                                             if v.is_floating_point()])).all(0)
    check['invalid'] = bad_perm | hidden | nonfinite | replay_err.ne(0)
    return delta, check


def _host(z):
    """Copy once per diagnostic bundle; never silently drop invalid cells."""
    import torch
    data = torch.stack([t.detach().double() for t in z.values()]).cpu().numpy()
    if not np.isfinite(data).all():
        raise ValueError("non-finite R17 diagnostics")
    return dict(zip(z, data))


def summarize_align(z, heads):
    """JSON summary for one parent, one layer, a fixed set of read heads.

    Mean contrasts use all reader/head cells. Rank statistics use valid
    cells only, with both the raw and the cast-sensitive denominators.
    These are descriptive cell counts. For inference retain the parent.
    """
    heads = [int(h) for h in heads]
    if (not heads or len(set(heads)) != len(heads) or min(heads) < 0
            or max(heads) >= z['A_fixed'].shape[1] or z['A_fixed'].shape[0] != 6):
        raise ValueError("expected 6 readers and unique in-range heads")
    x = {k: v[:, heads] for k, v in _host(z).items()}
    out = dict(n=int(x['A_fixed'].size), heads=heads, invalid=int(x['invalid'].sum()))
    limits = dict(q0_err=0., k0_err=0., anchor_err=0., A_native=1.e-9,
                  covariance_err=1.e-9, pair_err=1.e-9, trace_err=1.e-9,
                  decomposition_err=1.e-9, A_decomposition_err=1.e-9)
    for k, t in x.items():
        if k in limits:
            out[k] = float(np.abs(t).max())
        elif k.startswith("A_") or k in ('fro', 'fp64_floor', 'cast_proxy_fro'):
            out[k] = float(t.mean())
    out['limits'] = limits
    out['ok'] = out['invalid'] == 0 and all(out[k] <= bound for k, bound in limits.items())
    out['min_fro'] = float(x['fro'].min())
    out['max_cast_proxy_fro'] = float(x['cast_proxy_fro'].max())
    out['rho_valid'] = int(x['rho_valid'].sum())
    out['rho_cast_valid'] = int(x['rho_cast_valid'].sum())
    valid = x['rho_valid'].astype(bool)
    for k in ('rho', 'rho2'):
        out[k] = float(x[k][valid].mean()) if valid.any() else None
    out['rank1_bound'] = .5
    out['above_rank1_raw'] = int((valid & (x['rho2'] > .5 + 1.e-12)).sum())
    out['above_rank1'] = int(x['above_rank1'].sum())
    return out


def summarize_patch(z):
    """JSON diagnostics for a batch of edits of one mode.

    tv and mass0/1 sum over selected heads, delta_norm is measured before
    the output projection. The free mode is *allowed* to change group
    mass. In fixed mode allow a small FP32 softmax/reduction error and
    a separate rounding allowance for both casts of the unit mass.
    """
    x = _host(z)
    if not x['fixed'].size or np.ptp(x['fixed']) or np.ptp(x['cast_eps']):
        raise ValueError("do not mix edit modes or dtypes")
    fixed = bool(x['fixed'][0])
    out = dict(n=int(x['fixed'].size), mode='fixed' if fixed else 'free',
               invalid=int(x['invalid'].sum()))
    limits = dict(replay_err=0.)
    if fixed:
        eps = float(x['cast_eps'][0])
        limits.update(mass_err=2.e-6, cast_mass_err=eps / (1 - eps / 2) + 2.e-6)
    for k, t in x.items():
        if k in ('invalid', 'fixed', 'cast_eps'):
            continue
        peak = float(np.abs(t).max())
        out[k] = peak if k.endswith('_err') or k == 'bias_abs' else float(t.mean())
        out['max_' + k] = peak
    out['limits'] = limits
    out['ok'] = out['invalid'] == 0 and all(out[k] <= bound for k, bound in limits.items())
    return out
