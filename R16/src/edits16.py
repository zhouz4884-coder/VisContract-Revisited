"""R16 candidate attention edits before the output projection.

L,w [B,4,H,4] are actual, visible prompt-end logits and native probabilities
gathered by physical token position. V,K [B,H,4,D] are shared across the four
questions, Q [B,4,H,D]. GQA expansion, RoPE, visibility, grouping, and the
choice of layer belong to the caller. No labels or predictions enter here.

Callers must inspect invalid, native_excess, algebra_err and cross_err before
using results. Checks stay on the input device to avoid per-arm CPU barriers.
"""
import math
import torch


def _shape(L, w, ids):
    if L.ndim != 4 or L.shape[1::2] != (4, 4) or L.shape != w.shape:
        raise ValueError("expected matching [B,4,H,4] L,w")
    B, _, H, _ = L.shape
    if not B or not H or ids.shape != (B, 4):
        raise ValueError("expected nonempty batch, heads and [B,4] digit indices")
    if not L.is_floating_point() or not w.is_floating_point():
        raise TypeError("L and w must be floating point")
    return B, H


def _take(x, pair, dim):
    return torch.stack([x.select(dim, i) for i in pair], dim=dim)


def _max(x):
    return x.abs().flatten(1).amax(1)


def _worst(*errors):
    return torch.stack([_max(x) for x in errors]).amax(0)


def _center(x):
    a = x - x.mean(-1, keepdim=True)
    return a - a.mean(-2, keepdim=True)


def _offset(x):
    c = x.mean(1)
    return c - c.mean(-1, keepdim=True)


@torch.no_grad()
def cal(L, w, ids):
    """Mean mass x TV, and offsets in row and digit coordinates for one group.

    ids[b,j] is the zero-based identity of physical digit j. Every CAL row
    must be a permutation of 0..3. Pool groups by their actual batch sizes
    within a layer and vocabulary. For layer selection pool both vocabularies.
    """
    B, H = _shape(L, w, ids)
    x = L.double()
    c = _offset(x)
    tv = (x.softmax(-1) - (x - c[:, None]).softmax(-1)).abs().sum(-1) / 2
    score = (w.double().sum(-1) * tv).mean()
    # argsort sends each row offset back to the canonical digit axis.
    by_digit = c.gather(-1, ids.argsort(-1)[:, None, :].expand(B, H, 4))
    return score, c.mean(0), by_digit.mean(0)


def _pair(x, native):
    """[B,2,H,2] -> paired absolute weights and physical diagnostics."""
    odds = x[..., 0] - x[..., 1]
    b, d = (odds[:, 0] + odds[:, 1]) / 2, (odds[:, 0] - odds[:, 1]) / 2
    m = native.sum(-1)
    tot = m.sum(1)
    denom = torch.where(tot > 0, tot, 1.)
    pN = odds.sigmoid()
    pG = torch.stack((d, -d), dim=1).sigmoid()
    log_cd = torch.logaddexp(d, -d) - math.log(2.)
    log_cb = torch.logaddexp(b, -b) - math.log(2.)
    lam = (torch.logaddexp(torch.zeros_like(d), log_cd)
           - torch.logaddexp(log_cb, log_cd)).exp()
    mu = torch.where(tot > 0, (m * pG).sum(1) / denom, .5)
    pA = (1 - lam[:, None]) * mu[:, None] + lam[:, None] * pG
    # Preserve exact equality on the sole active row for one-sided mass.
    pA = torch.where(((m == 0).any(1)[:, None]) & (m > 0), pG, pA)
    wA = m[..., None] * torch.stack((pA, 1 - pA), -1)
    wG = m[..., None] * torch.stack((pG, 1 - pG), -1)
    coeff = (m[:, 0] / denom) * m[:, 1] * (1 - lam) * (d / 2).tanh()
    info = dict(b=b, d=d, M=m, lam=lam, coeff=coeff, zero_mass=(m == 0).any(1))
    for key, p in (("N", pN), ("A", pA), ("G", pG)):
        info["p_" + key] = p
        info["D_" + key] = p[:, 0] - p[:, 1]
    return wA, wG, info


def _native_check(x, w, fr, fq, w32):
    """Bound mismatches in absolute weight units, including tiny/zero masses.

    For a rounded weight y, allow half a storage ulp plus an FP32 softmax
    allowance for exp, subtraction, and reduction. Correct for estimating
    each row's mass from these same weights. An optional FP32 snapshot must
    reproduce the final cast exactly and pass its own independent check.
    """
    def residual(actual, prob):
        y = actual.double()
        precision = torch.finfo(actual.dtype)
        e = precision.eps / 2
        cast = (e / (1 - e)) * y + e * precision.tiny
        f = torch.finfo(torch.float32 if actual.dtype != torch.float64 else torch.float64)
        # A very small probability can have a large softmax exponent argument.
        budget = cast + f.eps * (8 - y.clamp_min(f.tiny).log()) * y + 2 * f.tiny
        m = y.sum(-1, keepdim=True)
        err = (y - m * prob).abs()
        excess = (err - budget - prob * budget.sum(-1, keepdim=True)).clamp_min(0)
        bad = ((y < 0) | (m > 1 + budget.sum(-1, keepdim=True))
               | ~torch.isfinite(y)).flatten(1).any(1)
        return _max(err), _max(excess), bad

    p = x.softmax(-1)
    pp = _take(_take(x, fq, 1), fr, -1).softmax(-1)
    err, excess, bad = residual(w, p)
    pe, px, pb = residual(_take(_take(w, fq, 1), fr, -1), pp)
    out = dict(native_err=err, pair_native_err=pe, native_excess=torch.maximum(excess, px),
               invalid=bad | pb | ~torch.isfinite(x).flatten(1).all(1))
    if w32 is not None:
        if w32.shape != w.shape or w32.dtype != torch.float32:
            raise ValueError("w32 must be a matching FP32 pre-cast snapshot")
        pre, ex, bad = residual(w32, p)
        ce = _max(w32.to(w.dtype).double() - w.double())
        out.update(precast_err=pre, cast_err=ce,
                   native_excess=torch.maximum(out["native_excess"], torch.maximum(ex, ce)),
                   invalid=out["invalid"] | bad)
    return out


def _dot_cross(Q, K, scale, donor, fr, fq, x, native, put_pair, diag, liveblocks=None):
    """Standard scaled dot-product attention with a pre-expanded GQA axis."""
    B, _, H, D = Q.shape
    if (B, 4, H, 4) != x.shape or K.shape != (B, H, 4, D) or donor.shape != (B,):
        raise ValueError("bad Q,K or donor shape")
    if scale is None:
        scale = 1 / math.sqrt(D)
    q = Q.transpose(1, 2)
    k = K
    q0, k0 = q.double(), k.double()
    qh = q0 - q0.mean(-2, keepdim=True)
    kh = k0 - k0.mean(-2, keepdim=True)
    raw = (q0 @ k0.transpose(-1, -2)) * scale
    diag["hlh_err"] = _max(_center(raw) - (qh @ kh.transpose(-1, -2)) * scale)
    diag["hlh_native_err"] = _max(_center(x.transpose(1, 2)) - _center(raw))

    # Keep the (receiver, mirror) axis for both Q and K. Dot identities
    # are verified before rounding. Actual crossings use native dtypes.
    q2, k2 = _take(q, fq, 2), _take(k, fr, 2)
    qx = torch.cat((q2, q2.index_select(0, donor)), 2)
    kx = torch.cat((k2, k2.index_select(0, donor)), 2)
    dot64 = (qx.double() @ kx.double().transpose(-1, -2)) * scale
    live = ((qx @ kx.transpose(-1, -2)) * scale).double()

    def d_matrix(logits):
        z = logits.reshape(B, H, 2, 2, 2, 2)
        e = z[..., 0] - z[..., 1]
        return (e[:, :, :, 0, :] - e[:, :, :, 1, :]) / 2

    d = d_matrix(dot64)
    dq = qx[:, :, ::2].double() - qx[:, :, 1::2].double()
    dk = kx[:, :, ::2].double() - kx[:, :, 1::2].double()
    interaction = ((dq[:, :, 1] - dq[:, :, 0]) * (dk[:, :, 1] - dk[:, :, 0])).sum(-1)
    residual = 2 * (d[..., 1, 1] - d[..., 1, 0] - d[..., 0, 1] + d[..., 0, 0]) / scale
    observed = _take(_take(x, fq, 1), fr, -1).transpose(1, 2)
    if liveblocks is not None:
        # Float comparisons use exact matrix dimensions of the actual attention kernel.
        ctl = lambda t: _take(_take(t.double(),fq,1),fr,-1).transpose(1,2)
        l00,l10,l01,l11=map(ctl,liveblocks)
        diag['repacked_gap']=_worst(live[..., :2, :2]-l00,live[...,2:,2:]-l11)
        live=torch.cat((torch.cat((l00,l01),-1),torch.cat((l10,l11),-1)),-2)
        diag['cross_path_err']=_worst(l01-l10.index_select(0,donor))
    diag.update(qk_d=d, qk_real_d=d_matrix(live), qk_identity_err=_max(residual - interaction),
                qk_native_err=_worst(live[..., :2, :2] - observed,
                                     live[..., 2:, 2:] - observed.index_select(0, donor)))
    for label, i, j in (("Qonly", 2, 0), ("Konly", 0, 2), ("QK", 2, 2)):
        logits = live[..., i:i+2, j:j+2].transpose(1, 2)
        target = logits.softmax(-1) * native.sum(-1, keepdim=True)
        put_pair(label, fq, target - native)


@torch.no_grad()
def edits(L, w, V, fr, fq, ids, *, row=None, digit=None, Q=None, K=None, scale=None,
          donor=None, w32=None, liveblocks=None):
    """Return (arm -> FP64 head delta [B,4,H,D], diagnostic tensors).

    fr is an increasing physical row pair. fq gives the two original question
    indices in that same physical order and must never be sorted. Each batch
    shares fr and fq. Row and digit templates are CAL [H,4] tensors. Donor
    holds the index of the mirror in this batch for each receiver.

    Wrong shifts the C4 column offset one physical column to the right.
    C4in replaces only the focal pair's internal split, C4out only its mass
    and the other pair. Both edit all questions. Shuffle is G using the first
    focal question and the lowest-index nonfocal question, same digit pair.
    """
    B, H = _shape(L, w, ids)
    if V.ndim != 4 or V.shape[:3] != (B, H, 4):
        raise ValueError("expected shared values [B,H,4,D]")
    if (len(fr) != 2 or not 0 <= fr[0] < fr[1] < 4 or len(fq) != 2
            or len(set(fq)) != 2 or not all(0 <= i < 4 for i in fq)):
        raise ValueError("invalid physical rows or query pair")
    if (row is not None and row.shape != (H, 4)) or (digit is not None and digit.shape != (H, 4)):
        raise ValueError("expected CAL offsets [H,4]")
    x, native, v = L.double(), w.double(), V.double()
    diag = _native_check(x, w, fr, fq, w32)
    diag["invalid"] |= ~torch.isfinite(v).flatten(1).all(1)
    zero = v.new_zeros((B, 4, H, v.shape[-1]))
    out = {"N": zero}
    lp, wp, vp = _take(x, fr, -1), _take(native, fr, -1), _take(v, fr, 2)
    def put_pair(label, questions, diff):
        delta = torch.einsum("bqhc,bhcd->bqhd", diff, vp)
        full = torch.zeros_like(zero)
        full[:, questions[0]], full[:, questions[1]] = delta[:, 0], delta[:, 1]
        out[label] = full
        return delta

    pair, base = _take(lp, fq, 1), _take(wp, fq, 1)
    wa, wg, info = _pair(pair, base)
    diag.update(info)
    a, g = put_pair("A", fq, wa - base), put_pair("G", fq, wg - base)
    r = info["coeff"][..., None] * (vp[:, :, 0] - vp[:, :, 1])
    diag["r"] = r
    diag["algebra_err"] = _worst(
        wa.sum(-1) - info["M"], wg.sum(-1) - info["M"], wa.sum(1) - wg.sum(1),
        info["D_A"] - info["D_N"], info["D_G"] - (info["d"] / 2).tanh(),
        g[:, 0] - a[:, 0] - r, g[:, 1] - a[:, 1] + r,
        (g - a).sum(1), (-wa).clamp_min(0), (-wg).clamp_min(0))
    shuffled = [fq[0], next(i for i in range(4) if i not in fq)]
    ns = _take(wp, shuffled, 1)
    _, gs, _ = _pair(_take(lp, shuffled, 1), ns)
    put_pair("Shuffle", shuffled, gs - ns)

    c = _offset(x)
    m4 = native.sum(-1, keepdim=True)
    diag["M4"] = m4.squeeze(-1)
    def put_full(label, target):
        out[label] = torch.einsum("bqhc,bhcd->bqhd", target - native, v)

    def by_offset(offset):
        return (x - offset[:, None]).softmax(-1) * m4

    c4 = by_offset(c)
    put_full("C4", c4)
    put_full("Wrong", by_offset(c.roll(1, -1)))
    if row is not None:
        put_full("Row", by_offset(row.double()[None]))
    if digit is not None:
        dc = digit.double()[None].expand(B, H, 4)
        put_full("Digit", by_offset(dc.gather(-1, ids.long()[:, None, :].expand(B, H, 4))))

    # Cross the internal and external splits. Use measured native ratios
    # wherever defined, falling back to logits for a zero-mass pair.
    beta = c[..., fr[0]] - c[..., fr[1]]
    centered = lp - _take(c, fr, -1)[:, None]
    pC = centered.softmax(-1)
    pc = _take(pC, fq, 1)[..., 0]
    mc = _take(c4, fr, -1).sum(-1, keepdim=True)
    mn = wp.sum(-1, keepdim=True)
    pn = torch.where(mn > 0, wp / torch.where(mn > 0, mn, 1.), lp.softmax(-1))
    cin, cout = native.clone(), c4.clone()
    for j, col in enumerate(fr):
        cin[..., col] = (mn * pC)[..., j]
        cout[..., col] = (mc * pn)[..., j]
    put_full("C4in", cin)
    put_full("C4out", cout)
    diag.update(beta=beta, b_C4=info["b"] - beta, D_C4=pc[:, 0] - pc[:, 1],
                M_C4=_take(mc.squeeze(-1), fq, 1),
                cross_err=_worst(mn * pn - wp, mc * pC - _take(c4, fr, -1),
                                 c4.sum(-1, keepdim=True) - m4, cin.sum(-1, keepdim=True) - m4,
                                 cout.sum(-1, keepdim=True) - m4))
    if donor is not None:
        if Q is None or K is None:
            raise ValueError("mirror indices require Q and K")
        _dot_cross(Q, K, scale, donor, fr, fq, x, base, put_pair, diag,liveblocks)
    return out, diag
