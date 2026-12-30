"""R13 §3 fallback control. Invoke only for an endpoint selected on CAL.

Inputs are conditional probabilities on the same, already visible N rows.
Supply the complete head axis. For a caller-side query slice, use
step=(forward_step, first_logical_query_row). No global RNG is consumed.
Coordinates, if available, are normalized [N,2] in logical row order.

Coverage is sum(matched_mass)/sum(target_mass) *per model, end, seed*.
A zero denominator is unresolved. Sum stats before dividing. For diagnostics,
divide *_gap_mass by matched_mass for mean absolute discrepancies weighted
by target alpha*TV. Counts, spans, and candidate TV on failures are excluded.
"""
from __future__ import annotations

import hashlib
import json

import torch


SEEDS = (1301, 1302, 1303)
FIELDS = (
    "target_mass", "matched_mass", "failed_mass", "tiny_mass",
    "points", "eligible", "matched", "failed", "tiny",
    "candidate_mass", "separation_mass", "tv_rel_gap_mass",
    "count_gap_mass", "span_gap_mass",
    "target_count_mass", "candidate_count_mass",
    "target_span_mass", "candidate_span_mass", "coords2d_points",
)
MIN_MASS = 1e-10
_STREAMS = 16
_TRIALS = 4
# This bounds the large [chunk, streams, N] working arrays, not the input.
_WORKING_ELEMENTS = 1 << 20


def _context(model, j, turn, step, layer, end, seed):
    # Canonical context, independent of Python's randomized hash and batch size.
    data = ["rand13-v1", str(model), str(j), str(turn), str(step),
            str(layer), end, int(seed)]
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little", signed=True)


def _orders(context, heads, rows, n):
    """Stateless SplitMix64 keys: 15 head, 26 row, 6 stream, 16 position bits.

    Signed int64 operations wrap modulo 2**64. Masks implement logical shifts.
    Every position in one permutation receives a different key.
    """
    device = heads.device
    stream = torch.arange(_STREAMS, dtype=torch.int64, device=device)
    pos = torch.arange(n, dtype=torch.int64, device=device)
    counter = (heads << 48) + (rows << 22)
    z = (counter[:, None, None] + context
         + (stream[None, :, None] << 16) + pos[None, None, :])
    z = z - 7046029254386353131
    z = (z ^ ((z >> 30) & ((1 << 34)-1))) * -4658895280553007687
    z = (z ^ ((z >> 27) & ((1 << 37)-1))) * -7723592293110705685
    z = z ^ ((z >> 31) & ((1 << 33)-1))
    return z.argsort(dim=-1)


def _distance(i, j, coords, n):
    if coords is None:
        return (i-j).abs().to(torch.float64) / max(n-1, 1)
    return torch.linalg.vector_norm(coords[i]-coords[j], dim=-1)


def _draw(v, order):
    return v[:, None, :].expand(-1, order.shape[1], -1).gather(-1, order)


def _prefix(v):
    # Prefix at index r sums the r edges before r. Closing edge is separate.
    return torch.cat((torch.zeros_like(v[..., :1]), v.cumsum(-1)), dim=-1)


def _lengths(u, target, mean_full_tv):
    """At most 16 x 4 trial cycles. Each uses a prefix of a random order.

    For a random k-cycle E[TV] = k/N times the random full-cycle E[TV].
    Start at that estimate, then bracket by monotonicity of perimeter TV
    under appending a vertex. Four queries per stream, no exhaustive scan.
    """
    n = u.shape[-1]
    prefix = _prefix((u[..., 1:] - u[..., :-1]).abs() * .5)
    first = (target * n / mean_full_tv.clamp_min(1e-30)).round()
    k = first.clamp(2, n).to(torch.int64).expand(-1, _STREAMS, 1)
    lo, hi = torch.full_like(k, 2), torch.full_like(k, n)
    ends, tvs = [], []
    for iteration in range(_TRIALS):
        r = k-1
        tv = prefix.gather(-1, r) + .5*(u.gather(-1, r)-u[..., :1]).abs()
        ends.append(r)
        tvs.append(tv)
        if iteration+1 < _TRIALS:
            below = tv < target
            lo = torch.where(below, torch.minimum(k+1, hi), lo)
            hi = torch.where(below, hi, torch.maximum(k-1, lo))
            k = torch.minimum((lo+hi)//2, 2*k).clamp_min(2)
    return torch.cat(ends, -1), torch.cat(tvs, -1)


def _lex_min(valid, rel_error, count_error, span_error):
    # Treat sub-1e-12 differences in continuous ranking keys as roundoff.
    # The TV admissibility tests themselves are performed before rounding.
    mask = valid.flatten(1)
    for score in (torch.round(rel_error*1e12), count_error,
                  torch.round(span_error*1e12)):
        score = score.flatten(1)
        best = score.masked_fill(~mask, torch.inf).amin(1, keepdim=True)
        mask = mask & (score == best)
    # First in (stream, trial) order. A failed row is replaced downstream.
    return mask.to(torch.int32).argmax(1), mask.any(dim=1)


def _block(x, dest, alpha, order, coords):
    """Cycle sends u[j+1] to j, and u[0] to the last selected position."""
    b, n = x.shape
    tv0 = (x-dest).abs().sum(-1) * .5
    mass = alpha*tv0
    active = mass >= MIN_MASS
    target = tv0[:, None, None]
    sorted_x, source = x.sort(dim=-1, descending=True, stable=True)
    sorted_dest, receiver = dest.sort(dim=-1, descending=True, stable=True)
    torch._assert_async((sorted_x == sorted_dest).all(),
                        "dest must permute x exactly on visible rows")
    # Stable sorted ranks pair equal weights for the target's transport cost.
    # A candidate uses its sampled cycle's own source -> receiver mapping.
    span0 = (sorted_x*_distance(source, receiver, coords, n)).sum(-1)
    count0 = (x != dest).sum(-1).to(torch.float64)
    ranks = torch.arange(n, device=x.device, dtype=torch.float64)
    mean_full_tv = ((n-1-2*ranks)*sorted_x).sum(-1)/(n-1)
    u = _draw(x, order)
    r, tv = _lengths(u, target, mean_full_tv[:, None, None])
    # Compute TV versus dest by replacing only the affected edge terms.
    v = _draw(dest, order)
    change = (u[..., 1:]-v[..., :-1]).abs() - (u[..., :-1]-v[..., :-1]).abs()
    tail = u.gather(-1, r)
    end_v = v.gather(-1, r)
    separation = target + .5*(_prefix(change).gather(-1, r)
                             + (u[..., :1]-end_v).abs() - (tail-end_v).abs())
    counts = _prefix((u[..., 1:] != u[..., :-1]).to(torch.float64)).gather(-1, r)
    counts += (tail != u[..., :1]).to(torch.float64)
    distances = _distance(order[..., 1:], order[..., :-1], coords, n)
    spans = _prefix(u[..., 1:]*distances).gather(-1, r)
    spans += u[..., :1]*_distance(order[..., :1], order.gather(-1, r), coords, n)
    # Tiny rows never qualify. Avoid dividing by zero even on a dormant branch.
    ratio = tv / target.clamp_min(1e-30)
    valid = (active[:, None, None] & (10*tv >= 9*target) & (10*tv <= 11*target)
             & (10*separation >= target))
    idx, matched = _lex_min(valid, (ratio-1.).abs(),
                            (counts-count0[:, None, None]).abs(),
                            (spans-span0[:, None, None]).abs())
    row = torch.arange(b, device=x.device)

    def chosen(values):
        return values.flatten(1)[row, idx]

    rr = chosen(r)[:, None]
    cycle = order[row, idx//_TRIALS]
    old = x.gather(1, cycle)
    positions = torch.arange(n, device=x.device)[None, :]
    take = torch.where(positions < rr, positions+1,
                       torch.where(positions == rr, 0, positions))
    candidate = torch.empty_like(x).scatter_(1, cycle, old.gather(1, take))
    # Ineligible -> original; eligible but unmatched -> actual high assignment.
    prob = torch.where(matched[:, None], candidate,
                       torch.where(active[:, None], dest, x))
    w = mass*matched
    failed = active & ~matched
    n1 = torch.ones_like(mass)
    use2d = coords is not None and coords.shape[1] == 2
    count, span = chosen(counts), chosen(spans)
    stats = torch.stack((
        mass*active, w, mass*failed, mass*(~active),
        n1, active, matched, failed, ~active,
        alpha*chosen(tv)*matched, alpha*chosen(separation)*matched,
        w*(chosen(ratio)-1).abs(), w*(count-count0).abs(), w*(span-span0).abs(),
        w*count0, w*count, w*span0, w*span, n1 if use2d else torch.zeros_like(n1),
    ), dim=1)
    return prob, stats


@torch.no_grad()
def match(x, dest, alpha, model, j, turn, step, layer, end, seed, coords=None):
    """Return (probabilities like x, additive float64 stats in FIELDS order).

    x, dest [heads, query rows, N], alpha [heads, query rows, 1]. dest is the
    literal high-order reassignment of x, not a second softmax evaluation.
    coords may be [N,2] normalized spatial coordinates or [N] logical positions
    already normalized. Default: visible logical row index divided by N-1.
    """
    if end not in ("L", "H") or seed not in SEEDS:
        raise ValueError("use L/H and one of the three locked seeds")
    if x.ndim != 3 or x.shape != dest.shape or alpha.shape != (*x.shape[:2], 1):
        raise ValueError("expected x,dest [H,L,N], alpha [H,L,1]")
    if not x.is_floating_point() or x.dtype != dest.dtype:
        raise TypeError("x and dest must have the same floating dtype")
    if x.device != dest.device or x.device != alpha.device:
        raise ValueError("all probability tensors must share a device")
    offset = 0
    if isinstance(step, (tuple, list)):
        step, offset = step
    h, length, n = x.shape
    if not (0 <= offset and offset+length <= 2**26 and h <= 2**15 and n <= 2**16):
        raise ValueError("logical coordinates out of range")
    if coords is not None:
        coords = torch.as_tensor(coords, dtype=torch.float64, device=x.device)
        if coords.ndim == 1:
            coords = coords[:, None]
        if tuple(coords.shape) not in ((n, 1), (n, 2)):
            raise ValueError("coords must have N rows and one or two columns")
        torch._assert_async(torch.isfinite(coords).all(), "nonfinite coordinates")
    if n < 2 or h*length == 0:
        torch._assert_async((x == dest).all(), "no permutation possible")
        stats = torch.zeros(len(FIELDS), device=x.device, dtype=torch.float64)
        for name in ("points", "tiny"):
            stats[FIELDS.index(name)] = h*length
        if coords is not None and coords.shape[1] == 2:
            stats[FIELDS.index("coords2d_points")] = h*length
        return x.clone(), stats
    torch._assert_async((torch.isfinite(x) & (x >= 0)).all(), "bad probability")
    torch._assert_async(((alpha >= 0) & (alpha <= 1)).all(), "bad mass")
    context = _context(model, j, turn, step, layer, end, seed)
    x0, y0, a0 = x.reshape(-1,n), dest.reshape(-1,n), alpha.reshape(-1)
    chunk = max(1, _WORKING_ELEMENTS//(_STREAMS*n))
    out = torch.empty_like(x0)
    sums = []
    for start in range(0, h*length, chunk):
        stop = min(h*length, start+chunk)
        flat = torch.arange(start, stop, device=x.device)
        order = _orders(context, flat//length, flat%length+offset, n)
        sl = slice(start, stop)
        p, rows = _block(x0[sl].double(), y0[sl].double(), a0[sl].double(),
                         order, coords)
        out[sl] = p.to(x.dtype)
        sums.append(rows)
    return out.view_as(x), torch.cat(sums, dim=0).sum(0)
