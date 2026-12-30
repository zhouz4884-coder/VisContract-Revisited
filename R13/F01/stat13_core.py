"""Revision 2, sections 5–7. Pure calculations on 48 aligned DEV parents only.

The input order is DEV2, DEV1. A random arm must already be averaged within a
model and parent, over exactly 1301..1303. No data, filesystem or model access.
"""
from __future__ import annotations
import hashlib
import itertools
import math
from functools import lru_cache

import numpy as np

N, HALF, DRAWS, SEED = 48, 24, 50000, 6123012
SHA = "daca8ecd2703010aabe8ba31d6fd9432143af6553898f50c1db32dbd5ad84374"
EPS, SD_EPS = 1e-10, 1e-12
GROUPS = {"G": tuple("BENM"), "Q": ("Q",)}
FAMILIES = ("FA", "FB", "FS", "FM")
ARMS = ("LLL", "LLH", "LHL", "LHH", "HLL", "HLH", "HHL", "HHH", "21", "R", "S", "LLI", "HHI")
SUBSTITUTES = ("T", "P", "R", "S", "Q")
PRIORITY = ("T", "R", "S", "P", "Q")
OLD = {"G": {"mean": 8.80, "lo": 1.23}, "Q": {"mean": 13.16, "lo": 0.70}}


def need(test, *where):
    if not test:
        raise ValueError(where)


def vec(x):
    a = np.asarray(x, dtype=np.float64)
    need(a.shape == (N,) and np.isfinite(a).all(), "expected finite 48-parent vector", a.shape)
    return a


def exact(x, y):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-10, equal_nan=False)


@lru_cache(maxsize=1)
def indices():
    ids = np.random.default_rng(SEED).integers(0, HALF, (DRAWS, N), dtype=np.int64)
    ids[:, HALF:] += HALF
    need(hashlib.sha256(ids.astype("<i8", copy=False).tobytes()).hexdigest() == SHA,
         "R12 resampling index fingerprint mismatch")
    ids.flags.writeable = False
    return ids


@lru_cache(maxsize=1)
def weights():
    w = np.bincount((indices() + np.arange(DRAWS)[:, None] * N).ravel(),
                    minlength=DRAWS * N).reshape(DRAWS, N) / N
    w.flags.writeable = False
    return w


def summary(x):
    a = vec(x)
    loo = (a.sum() - a) / (N - 1)
    return dict(n=N, mean=float(a.mean()), dev2=float(a[:HALF].mean()), dev1=float(a[HALF:].mean()),
                wins=int((a > EPS).sum()), ties=int((np.abs(a) <= EPS).sum()), losses=int((a < -EPS).sum()),
                positive_sum=float(a.clip(min=0).sum()), negative_sum=float(a.clip(max=0).sum()),
                positive_per_parent=float(a.clip(min=0).mean()), negative_per_parent=float(a.clip(max=0).mean()),
                sd_parent=float(a.std(ddof=1)), loo_min=float(loo.min()), loo_max=float(loo.max()),
                loo_min_j=int(loo.argmin()), loo_max_j=int(loo.argmax()))


def _bands(names, point, error, joint=True):
    """Bootstrap errors around the *observed* estimates. Never resample errors."""
    point = np.asarray(point, float)
    need(error.shape == (DRAWS, len(names)) and point.shape == (len(names),)
         and np.isfinite(error).all() and np.isfinite(point).all(), "bad bootstrap array")
    sd = error.std(axis=0, ddof=1)
    active = sd > SD_EPS
    pct = point + np.quantile(error, [.025, .975], axis=0, method="linear")
    q = None
    if joint and active.any():
        mx = np.max(np.abs(error[:, active]) / sd[active], axis=1)
        q = float(np.quantile(mx, .95, method="linear"))
    rows = {}
    for i, k in enumerate(names):
        d = float(sd[i] * q) if q is not None and active[i] else None
        rows[k] = dict(mean=float(point[i]), active=bool(active[i]), bootstrap_sd=float(sd[i]),
                       ordinary=pct[:, i].tolist() if active[i] else [None, None],
                       lo=float(point[i] - d) if d is not None else None,
                       hi=float(point[i] + d) if d is not None else None)
    return dict(n_planned=len(names), n_active=int(active.sum()), q=q, rows=rows)


def family(columns, joint=True):
    need(columns, "empty family")
    names = tuple(columns)
    x = np.column_stack([vec(columns[k]) for k in names])
    mu = x.mean(axis=0)
    result = _bands(names, mu, weights() @ (x - mu), joint)
    for k, row in result["rows"].items():
        a = vec(columns[k])
        reason = None
        if not row["active"]:
            reason = ("constant" if np.ptp(a) <= SD_EPS else "constant_within_strata"
                      if max(np.ptp(a[:HALF]), np.ptp(a[HALF:])) <= SD_EPS else "bootstrap_sd_too_small")
        result["rows"][k] = {**summary(a), **row, "inactive_reason": reason}
    return result


def task_contrasts(values):
    """Return four families in order and separate descriptive diagnostics."""
    a = {k: vec(values[k]) for k in (*ARMS[:11], "CL", "CH")}
    ll, lh, hl, hh, t, x, p, end, k21 = (a[k] for k in ARMS[:9])
    g_l, g_lh, g_hl, g_h = lh - ll, hh - hl, x - t, end - p
    ia = ((g_hl - g_l) + (g_h - g_lh)) / 2
    iw = ((g_lh - g_l) + (g_h - g_hl)) / 2
    fa = {"g_L": g_l, "g_H": g_h, "LLH-CL": lh - a["CL"]}
    fb = {"21-12": k21 - ll, "22-21": end - k21, "21-LLH": k21 - lh,
          "21-P": k21 - p, "LLH-P": lh - p}
    fs = {}
    for z in SUBSTITUTES:
        if z == "Q" and z not in values:
            continue
        u = {"T": t, "P": p}[z] if z in ("T", "P") else vec(values[z])
        fs.update({z + "-12": u - ll, "21-" + z: k21 - u, "22-" + z: end - u})
    fm = {"g_LH": g_lh, "g_HL": g_hl, "22-CH": end - a["CH"], "P-T": p - t, "22-X": end - x,
          "J": (end - x) - (p - t), "g_H-g_L": g_h - g_l, "I_alpha": ia, "I_w": iw,
          "interaction3": g_h - g_hl - g_lh + g_l, "g_HL-g_L": g_hl - g_l}
    phi = np.zeros((3, N))
    for order in itertools.permutations(range(3)):
        cell, previous = list("LLL"), ll
        for i in order:
            cell[i] = "H"
            current = a["".join(cell)]
            phi[i] += (current - previous) / 6
            previous = current
    exact(phi[2], (g_l + g_h) / 3 + (g_lh + g_hl) / 6)
    exact(fb["21-12"], phi.sum(axis=0) - fb["22-21"])
    exact(ia + iw, g_h - g_l)
    exact(fs["22-P"] - fb["21-P"], fb["22-21"])
    exact(fb["21-P"] - fb["21-LLH"], fb["LLH-P"])
    exact(fm["J"], g_h - g_hl)
    diag = dict(phi_alpha=phi[0], phi_w=phi[1], phi_pi=phi[2],
                opposite_sign=((p - t) * (end - x) < 0).astype(float),
                low_negative_high_positive=((p < t) & (end > x)).astype(float))
    for c, other in (("LLH", "LLI"), ("HHH", "HHI")):
        if other in values:
            diag[c + "-" + other] = a[c] - vec(values[other])
    return {"FA": fa, "FB": fb, "FS": fs, "FM": fm}, diag


def precision(row, q):
    """Normal approximations for planning on this DEV variance, not attained power.

    n is a total number of paired parents. Each stratum gets half. The plug-in
    half-width includes zero power buffer. An additional conservative 80% target
    accounts for both sides of the equivalence region via a 90th percentile.
    """
    if not row["active"] or q is None:
        return None
    s, mean = row["sd_parent"], row["mean"]

    def pairs(crit, distance, buffer=0.):
        if distance <= 0:
            return None
        return max(4, 2 * (math.floor(((crit + buffer) * s / distance) ** 2 / 2) + 1))

    def estimate(crit):
        return dict(critical=crit, n_halfwidth_lt2=pairs(crit, 2.),
                    n_direction80=pairs(crit, mean, .84162123357),
                    n_noninferior80=pairs(crit, 2. - mean, .84162123357),
                    n_equivalent80=pairs(crit, 2. - abs(mean), 1.28155156554))

    return dict(sd_parent=s, mean_assumed=mean, ordinary=estimate(1.95996398454),
                simultaneous=estimate(q))


def significant(row, side="lo", threshold=0.):
    return bool(row.get("active") and row.get(side) is not None and
                (row[side] > threshold if side == "lo" else row[side] < threshold))


def equivalent(row):
    return significant(row, "lo", -2.) and significant(row, "hi", 2.)


def nonnegative(row):
    return row["dev2"] >= 0 and row["dev1"] >= 0


def decide(families, controls, auxiliary, technical):
    """Only group-level simultaneous limits enter decisions. R12 remains frozen."""
    need(type(technical) is bool, "explicit technical audit required")
    result = {}
    for group in GROUPS:
        fa, fb, fs, fm = [
            {k[2:]: row for k, row in families[f]["rows"].items() if k.startswith(group + ".")}
            for f in FAMILIES
        ]
        need(tuple(fa) == ("g_L", "g_H", "LLH-CL") and len(fb) == 5 and len(fm) == 11 and
             len(fs) in (12, 15), "incomplete or unordered group", group)
        need(all(type(controls[group][e]) is bool for e in "LH"), "explicit control flags")
        checks = {k: dict(lower_positive=significant(row), splits_nonnegative=nonnegative(row))
                  for k, row in fa.items()}
        individual = {k: technical and all(c.values()) for k, c in checks.items()}
        low = individual["LLH-CL"] and controls[group]["L"]
        high = technical and significant(fm["22-CH"]) and controls[group]["H"]
        primary = individual["g_L"] and individual["g_H"] and low
        conflicts = []
        for metric in ("soft", "nkl"):
            for k in fa:
                row = auxiliary[group][metric][k]
                if row["dev2"] < 0 and row["dev1"] < 0:
                    conflicts.append([metric, k])
        budget_components = dict(FA=primary, old_21_gt_12=OLD[group]["lo"] > 0,
                                 LLH_noninferior=significant(fb["21-LLH"], "hi", 2),
                                 P_behind_gt2=significant(fb["21-P"], "lo", 2),
                                 LLH_gt_P=significant(fb["LLH-P"]))
        substitutes = {}
        for z in SUBSTITUTES:
            if z + "-12" not in fs:
                continue
            gain, gap, full = fs[z + "-12"], fs["21-" + z], fs["22-" + z]
            passes = technical and significant(gain) and significant(gap, "hi", 2.)
            ruled_out = technical and (significant(gain, "hi", 0.) or significant(gap, "lo", 2.))
            substitutes[z] = dict(improves=technical and significant(gain),
                                  improves_gt2=technical and significant(gain, "lo", 2.),
                                  noninferior21=technical and significant(gap, "hi", 2.),
                                  equivalent21=technical and equivalent(gap),
                                  equivalent22=technical and equivalent(full),
                                  replace=passes, matches22=passes and equivalent(full),
                                  status="supported" if passes else "excluded_for_this_arm" if ruled_out else "unresolved")
        result[group] = dict(
            technical=technical, FA=primary, FA_components=checks, native_gain=individual["g_L"],
            high_dependence=individual["g_H"], low_specific=low, high_specific=high,
            control_valid=controls[group], U_only=bool(conflicts), conflicts=conflicts,
            budget=all(budget_components.values()), budget_components=budget_components,
            practical_to_noninferior=all(budget_components.values()) and OLD[group]["lo"] > 2,
            original_R12_21_minus_12=OLD[group], substitutes=substitutes,
            shape_flip=technical and significant(fm["P-T"], "hi") and significant(fm["22-X"]),
            interaction3=technical and (significant(fm["interaction3"]) or significant(fm["interaction3"], "hi")))
    # One follow-up globally, selected by arm before group.
    eligible = {g: next((z for z in PRIORITY if r["substitutes"].get(z, {}).get("replace")), None)
                for g, r in result.items()}
    eligible = {g: z for g, z in eligible.items() if z is not None}
    primary_groups = [g for g in GROUPS if result[g]["FA"]]
    if not technical:
        followup = dict(action="REPAIR", groups=[])
    elif eligible:
        followup = dict(action="DONOR_FREE", groups=list(GROUPS), candidates=eligible,
                        technique=next(z for z in PRIORITY if z in eligible.values()))
    elif primary_groups:
        followup = dict(action="EQUAL_LENGTH", groups=primary_groups)
    else:
        followup = dict(action="STOP", groups=[])
    return dict(technical_valid=technical, groups=result, replicated=len(primary_groups) == 2,
                followup=followup, independent_confirmation_authorized=False,
                deployment_decision_changed=False)
