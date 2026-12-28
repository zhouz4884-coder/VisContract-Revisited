"""Blind candidate screen. No knowledge of model depth or tail labels is required.
Bits 1 denote thin. Loss callback returns a vector of page-level means on fixed histories.
The screen calls only n+1 masks and at most 3 double-recovery masks.
"""
from itertools import combinations, permutations
import numpy as np


def candidates(loss, n, width=3):
    """loss(mask)->[pages]. Keep the anchor and the single recoveries for reuse."""
    if not 2 <= width <= n:
        raise ValueError("width")
    full = (1 << n) - 1
    base = np.asarray(loss(full), dtype=float)
    single = np.stack([loss(full ^ (1 << i)) for i in range(n)], axis=-1)
    q = base[..., None] - single
    scores = q.mean(axis=0)
    if base.ndim != 1 or not np.isfinite(q).all():
        raise ValueError("Expected one finite value per page")
    order = np.argsort(-scores, kind="stable")
    if width < n and np.isclose(scores[order[width-1]], scores[order[width]]):
        return dict(status="uncertain_candidate_boundary", q=scores.tolist())
    pairs = {}
    for i, j in combinations(sorted(int(t) for t in order[:width]), 2):
        pair_mask = full ^ (1 << i) ^ (1 << j)
        d = base - single[:, i] - single[:, j] + np.asarray(loss(pair_mask))
        if not np.isfinite(d).all():
            raise ValueError("Nonfinite double recovery")
        pairs[(i, j)] = d
    keys = sorted(pairs, key=lambda p: -pairs[p].mean())
    winner = keys[0]
    status = "candidate"
    if pairs[winner].mean() <= 0:
        status = "no_positive_interaction"
    elif len(keys)>1 and np.isclose(pairs[winner].mean(), pairs[keys[1]].mean()):
        status = "uncertain_winner"
    return dict(status=status, q=scores.tolist(), pair=list(winner),
                interactions=[dict(pair=list(p), mean=float(pairs[p].mean()),
                                   n_positive=int((pairs[p]>0).sum())) for p in keys])


def exchange_masks(n, k, pair, rng):
    """Independent uniform four-mask matched exchange. All masks have k low blocks."""
    i, j = pair
    if not 2 <= k <= n - 2 or i == j or min(pair) < 0 or max(pair)>=n:
        raise ValueError("Check pair and k")
    draw = rng.choice(sorted(set(range(n)) - set(pair)), size=k, replace=False)
    a, b = [int(x) for x in draw[:2]]
    s = sum(1 << int(t) for t in draw[2:])
    return [s | (1 << u) | (1 << v) for u, v in [(i, j), (a, b), (i, a), (j, b)]]


def logit_check(z00, z10, z01, z11, teacher):
    """z00 both HIGH inside one fixed background, z11 both LOW. Last dimension vocab.
    Diagnostic for future logged logits only. No GPU or model is invoked here.
    """
    z00, z10, z01, z11, teacher = [np.asarray(t, float) for t in (z00,z10,z01,z11,teacher)]
    def lp(z):
        return z - np.logaddexp.reduce(z, axis=-1, keepdims=True)
    def kl(logp, logq):
        return (np.exp(logp) * (logp - logq)).sum(-1)
    zstar = z10 + z01 - z00
    lt = lp(teacher)
    l0, li, lj, lr, ls = map(lp, (z00, z10, z01, z11, zstar))
    overlap = np.logaddexp.reduce(li + lj - l0, axis=-1)
    forward_cost = kl(ls, lr)
    signed = ((np.exp(ls) - np.exp(lt)) * (z11 - zstar)).sum(-1)
    total = kl(lt, lr) - kl(lt, li) - kl(lt, lj) + kl(lt, l0)
    np.testing.assert_allclose(total, overlap + forward_cost + signed, atol=1e-9)
    # True cosine of the likelihood ratio changes, under the common p00 weight.
    norm_i2 = np.expm1(np.logaddexp.reduce(2 * li - l0, axis=-1))
    norm_j2 = np.expm1(np.logaddexp.reduce(2 * lj - l0, axis=-1))
    denom = np.sqrt(np.maximum(norm_i2, 0) * np.maximum(norm_j2, 0))
    cosine = np.divide(np.expm1(overlap), denom, where=denom>1e-12,
                       out=np.full_like(denom, np.nan))
    return dict(total=total, overlap=overlap, cosine=cosine,
                forward_cost=forward_cost, signed=signed)

