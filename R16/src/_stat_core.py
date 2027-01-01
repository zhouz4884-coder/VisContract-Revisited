"""Numerical routines for R16. Pure CPU operations on fully paired parent data."""
from itertools import permutations
from math import comb

import numpy as np


PRIMARY = ("H1_W", "H2_K", "H3_G")
SEED = 105611
DRAWS = 50000
NEAR = 1.e-4  # fixed in TextMatch01/matching.py
IDX = np.arange(4)
PERMS = np.array(list(permutations(range(4))))
CYCLES = [p for k in (2, 3, 4) for p in permutations(range(4), k) if min(p) == p[0]]


def paired_direction(positive, negative):
    """Exact two-sided sign test conditional on nonzero parents, not a test of the mean."""
    n = positive + negative
    if not n:
        return 1.
    return min(1., 2 * sum(comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)


def draws_matrix(strata, draws, seed, stratified):
    """Parent multiplicities. Ordinary draws reproduce r16_score.evaluate's RNG stream."""
    n = len(strata)
    rng = np.random.default_rng(seed)
    labels = np.asarray(strata)
    if labels.ndim != 1:
        raise ValueError("expected one stratum code per parent")
    indices = [np.flatnonzero(labels == code) for code in np.unique(labels)]
    if stratified and (len(indices) != 12 or len({len(i) for i in indices}) != 1):
        raise ValueError("expected 12 balanced design strata")
    result = np.empty((draws, n), dtype=np.float64)
    for start in range(0, draws, 250):
        k = min(250, draws - start)
        if stratified:
            m = len(indices[0])
            samples = np.concatenate([i[rng.integers(m, size=(k, m))] for i in indices], 1)
        else:
            samples = rng.integers(n, size=(k, n))
        flat = (samples + n * np.arange(k)[:, None]).ravel()
        result[start:start+k] = np.bincount(flat, minlength=k*n).reshape(k, n)
    return result


def direction(interval, degenerate):
    if degenerate:
        return "uncertain"
    return "positive" if interval[0] > 0 else "negative" if interval[1] < 0 else "uncertain"


def infer(columns, strata, *, draws=DRAWS, seed=SEED, family=PRIMARY, equivalence=(),
          units_logit=()):
    """Named paired parent contrasts. Adjust only the stated family, by Bonferroni.

    Raw intervals are always retained, even when the bootstrap is uninformative.
    A sparse direction test conditions on the number of nonzero parents, so it
    should never be substituted for an estimate or CI of the average effect.
    """
    n = len(strata)
    names = list(columns)
    x = np.asarray([columns[k] for k in names], np.float64).T
    if n < 2 or x.shape != (n, len(names)) or not np.isfinite(x).all() or not names:
        raise ValueError("invalid paired parent matrix")
    if not set(family).issubset(names) or not set(equivalence).issubset(names):
        raise ValueError("missing a declared contrast")
    a = .05 / max(1, len(family))
    q = [a/2, 1-a/2, .025, .975, .05, .95]
    res = {}
    for j, key in enumerate(names):
        v = x[:, j]
        p, z, m = (int((v > 0).sum()), int((v == 0).sum()), int((v < 0).sum()))
        se = float(v.std(ddof=1) / np.sqrt(n))
        res[key] = dict(mean=float(v.mean()), se=se, positive=p, zero=z, negative=m,
                        coverage=1-a if key in family else .95, sign_p=paired_direction(p, m),
                        sparse=p+m < 10, units="logit" if key in units_logit else "fraction")
        if key in family:
            res[key]["mde80"] = 3.24 * se
    for stratified in (False, True):
        matrix = draws_matrix(strata, draws, seed, stratified)
        for start in range(0, len(names), 32):
            sample = matrix @ x[:, start:start+32] / n
            limits = np.quantile(sample, q, axis=0, overwrite_input=True).T
            for off, quantiles in enumerate(limits):
                j = start + off
                key, row = names[j], res[names[j]]
                adj, ordinary, eq = [v.tolist() for v in quantiles.reshape(3, 2)]
                interval = adj if key in family else ordinary
                deg = bool(np.ptp(x[:, j]) == 0 or interval[0] == interval[1])
                ci = dict(interval=interval, ci95=ordinary, degenerate=deg,
                          direction=direction(interval, deg))
                if key in equivalence:
                    ci.update(ci90=eq, equivalent_2pp=bool(not deg and eq[0] != eq[1]
                                                          and -.02 < eq[0] and eq[1] < .02))
                if stratified:
                    row["stratified"] = ci
                else:
                    row.update(ci)
                if not stratified and key in family and key not in units_logit:
                    row["positive_thresholds_pp"] = {
                        str(m): {"point_at_least": row["mean"] >= m/100,
                                 "lower_exceeds": not deg and interval[0] > m/100}
                        for m in (1, 2, 3, 5)}
        del matrix
    return res


def aligned(z, truth):
    return np.take_along_axis(z, truth[:, None, :], axis=2)


def margins(s):
    """Truth-aligned scores in, m per question, Gamma, and one actual worst cycle out."""
    delta = s[:, IDX, IDX, None] - s
    delta[:, IDX, IDX] = np.inf
    cost = np.stack([(s[:, c, c] - s[:, c, c[1:] + c[:1]]).mean(1) for c in CYCLES], 1)
    gamma = cost.min(1)
    perm_cost = np.stack([(s[:, IDX, IDX] - s[:, IDX, p]).sum(1) / (IDX != p).sum()
                          for p in PERMS[1:]], axis=1)
    if not np.allclose(gamma, perm_cost.min(1), atol=1e-10, rtol=1e-10):
        raise ValueError("cycle and permutation Gamma disagree")
    return delta.min(2), gamma, cost.argmin(1)


def assignments(z, truth):
    """Match TextMatch01's greedy gap rule; break ties in original columns only."""
    n = len(z)
    r = np.arange(n)
    values = np.stack([z[:, IDX, p].sum(1) for p in PERMS], axis=1)
    ties = (values == values.max(1, keepdims=True)).sum(1) > 1
    joint = PERMS[values.argmax(1)] == truth
    greedy = np.zeros_like(truth)
    taken = np.zeros((n, 4), dtype=bool)
    rem = z.copy()
    for step in range(4):
        if step < 3:
            order = np.sort(rem, axis=2)
            gap = order[:, :, -1] - order[:, :, -2]
            row = np.where(taken, -np.inf, gap).argmax(1)
        else:
            row = (~taken).argmax(1)
        col = rem[r, row].argmax(1)
        greedy[r, row] = col
        taken[r, row] = True
        rem[r, :, col] = -np.inf
    good = greedy == truth
    return dict(greedy_exact=int(good.sum()), greedy_all=int(good.all(1).sum()),
                joint_exact=int(joint.sum()), joint_all=int((joint.all(1) & ~ties).sum()),
                joint_ties=int(ties.sum()))


def distribution(v):
    x = np.asarray(v, dtype=np.float64).ravel()
    if not x.size:
        return dict(n=0)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite distribution")
    return dict(n=int(x.size), mean=float(x.mean()), positive=int((x > 0).sum()),
                negative=int((x < 0).sum()), zero=int((x == 0).sum()),
                near=int((np.abs(x) <= NEAR).sum()),
                quantiles=np.quantile(x, [0, .05, .25, .5, .75, .95, 1]).tolist())


def match(z, truth):
    s = aligned(z, truth)
    gap, gamma, worst = margins(s)
    m = gap.min(1)
    centered = s - s.mean(1, keepdims=True)
    ctr_gap, ctr_gamma, _ = margins(centered)
    if not np.allclose(gamma, ctr_gamma, atol=1.e-10, rtol=1.e-10):
        raise ValueError("column shift changed Gamma")
    state = np.where(m > 0, 0, np.where(gamma > 0, 1, 2))
    base = dict(tables=len(z), strict_candidates=int((gap > 0).sum()),
                all_strict=int((state == 0).sum()), separated=int((state == 1).sum()),
                nonpositive_gamma=int((state == 2).sum()), m=distribution(m),
                gamma=distribution(gamma), center_strict=int((ctr_gap > 0).sum()),
                center_all=int((ctr_gap.min(1) > 0).sum()),
                center_repaired=int(((gap <= 0) & (ctr_gap > 0)).sum()),
                center_broken=int(((gap > 0) & (ctr_gap <= 0)).sum()),
                **assignments(z, truth))
    return dict(gap=gap, gamma=gamma, m=m, state=state, worst=worst, counts=base)


def row_standardize(z):
    center = z - z.mean(2, keepdims=True)
    sd = z.std(2, keepdims=True)
    return np.divide(center, sd, out=np.zeros_like(z), where=sd > 0)


def energy(after, before, noise):
    """Per-table row/double-centered squared energies in the SAME physical frame."""
    delta = after - before
    row = delta - delta.mean(2, keepdims=True)
    double = row - row.mean(1, keepdims=True)
    den = np.square(row).sum((1, 2))
    num = np.square(double).sum((1, 2))
    valid = den > noise
    ratio = np.divide(num, den, out=np.zeros_like(num), where=valid)
    summary = dict(row=distribution(den), double=distribution(num),
                   ratio=distribution(ratio[valid]), ratio_na=int((~valid).sum()),
                   pooled_ratio=float(num[valid].sum()/den[valid].sum()) if valid.any() else None)
    return summary, np.stack([den, num, valid], 1)
