"""Signed g_L prediction. Every draw fits both directions separately by model."""
from __future__ import annotations

import numpy as np

from stat13_core import DRAWS, EPS, GROUPS, HALF, N, _bands, exact, indices, need, significant, vec

FEATURES = ("B_F", "d2", "top1", "KL_in", "KL_out")
BASELINES = ("zero", "train_mean", "train_median")
METHODS = FEATURES + BASELINES
PRIMARY = "d2_minus_B_F"


def _predict(x, y, train, test):
    """Vector of independent univariate OLS regressions, all with intercept.

    Subtract a training entry first so exactly constant features always have
    zero variance, regardless of rounding in the training mean.
    """
    tx, ty = x[train], y[train, None]
    origin = tx[:, :1, :]
    centered = tx - origin
    mu_x = centered.mean(axis=1, keepdims=True)
    centered -= mu_x
    mu_y = ty.mean(axis=1, keepdims=True)
    numerator = np.sum(centered * (ty - mu_y), axis=1, keepdims=True)
    denominator = np.sum(centered * centered, axis=1, keepdims=True)
    slope = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    fitted = mu_y + slope * ((x[test] - origin) - mu_x)
    baselines = np.concatenate((np.zeros_like(mu_y), mu_y, np.median(ty, axis=1, keepdims=True)), axis=2)
    return np.concatenate((fitted, np.broadcast_to(baselines, (*test.shape, len(BASELINES)))), axis=2)


def refit_errors(y, features, chunk=2048):
    """Row 0 is the observed MAE. Rows 1..50000 are refitted bootstrap MAEs."""
    y = vec(y)
    x = np.column_stack([vec(features[k]) for k in FEATURES])
    draws = indices()
    out = np.empty((DRAWS + 1, len(METHODS)), dtype=float)
    observed = np.empty((N, len(METHODS)), dtype=float)
    for start in range(0, DRAWS + 1, chunk):
        end = min(start + chunk, DRAWS + 1)
        if start:
            ids = draws[start - 1:end - 1]
        else:
            ids = np.vstack((np.arange(N), draws[:end - 1]))
        first, second = ids[:, :HALF], ids[:, HALF:]
        for i, (train, test) in enumerate(((second, first), (first, second))):
            pred = _predict(x, y, train, test)
            if not start:
                observed[test[0]] = pred[0]
            mae = np.abs(pred - y[test, None]).mean(axis=1)
            if i == 0:
                out[start:end] = mae / 2
            else:
                out[start:end] += mae / 2
    need(np.isfinite(out).all(), "invalid OLS predictions")
    exact(out[0], np.abs(observed - y[:, None]).mean(axis=0))
    return out, observed


def _signs(x):
    return np.where(np.abs(x) <= EPS, 0, np.sign(x))


def sign_report(y, fitted):
    truth, pred = _signs(y), _signs(fitted)
    result = {}
    for label, val in (("negative", -1), ("tie", 0), ("positive", 1)):
        valid = truth == val
        result[label] = dict(n=int(valid.sum()), correct=int((valid & (truth == pred)).sum()),
                             predicted=int((pred == val).sum()))
    result["accuracy"] = float((truth == pred).mean())
    return result


def _describe(y, mae, fitted, absolute):
    """For groups average model absolute errors before taking page means.

    Group sign accuracy is reported separately on model-mean predictions and
    model-mean targets. This does not change the order used to compute MAE.
    """
    exact(mae[0], absolute.mean(axis=0))
    delta = mae - mae[:, :1]
    bands = _bands(METHODS, mae[0], mae[1:] - mae[0], joint=False)["rows"]
    gap = _bands(METHODS, delta[0], delta[1:] - delta[0], joint=False)["rows"]
    res = {}
    for i, name in enumerate(METHODS):
        diff = absolute[:, i] - absolute[:, 0]
        res[name] = dict(mae=bands[name]["mean"], ordinary=bands[name]["ordinary"],
                         dev2=float(absolute[:HALF, i].mean()), dev1=float(absolute[HALF:, i].mean()),
                         minus_B_F=gap[name]["mean"], minus_B_F_ordinary=gap[name]["ordinary"],
                         minus_B_F_dev2=float(diff[:HALF].mean()), minus_B_F_dev1=float(diff[HALF:].mean()),
                         signs=sign_report(y, fitted[:, i]))
    return res


def predict(targets, features, technical=True):
    """Features are CAL-normalized outside the routine. Never impute a bad layer.

    A missing model invalidates its complete group. Keep valid groups separate,
    without treating any resampled statistics as 48 parent observations.
    """
    descriptions, unavailable, oof, raw = {}, [], [], {}
    for m, target in targets.items():
        y = vec(target)
        x = features[m]
        a, b = (np.asarray(x[f], dtype=float) for f in FEATURES[:2])
        if np.isnan(a).all() and np.isnan(b).all():
            unavailable.append(m)
            continue
        mae, pred = refit_errors(y, x)
        abs_err = np.abs(pred - y[:, None])
        raw[m] = y, mae, pred, abs_err
        descriptions["model_" + m] = _describe(y, mae, pred, abs_err)
        for j in range(N):
            oof.append(dict(model=m, j=j, split="DEV2" if j < HALF else "DEV1", g_L=float(y[j]),
                            **{"feature_" + f: float(x[f][j]) for f in FEATURES},
                            **{"pred_" + f: float(pred[j, i]) for i, f in enumerate(METHODS)}))
    samples = {}
    for g, members in GROUPS.items():
        if not all(m in raw for m in members):
            continue
        grouped = [np.mean([raw[m][i] for m in members], axis=0) for i in range(4)]
        descriptions["group_" + g] = _describe(*grouped)
        samples[g] = grouped[1][:, 1] - grouped[1][:, 0]
    complete = len(samples) == len(GROUPS)
    result = dict(target="signed_g_L", primary=PRIMARY, trained_per_model=True,
                  group_mae="mean of per-model MAEs", group_sign="sign of group mean prediction vs group mean target",
                  unavailable_models=unavailable, complete=complete, descriptions=descriptions, q=None, groups={})
    if samples:
        joint = np.column_stack(list(samples.values()))
        fit = _bands(list(samples), joint[0], joint[1:] - joint[0], joint=complete)
        result["q"] = fit["q"]
    for g in GROUPS:
        if g not in samples:
            result["groups"][g] = dict(resolved=False, beats_displacement=False, useful=False,
                                       reason="no_common_valid_layer")
            continue
        row = fit["rows"][g]
        reports = descriptions["group_" + g]
        d2 = reports["d2"]
        split = [d2["minus_B_F_dev2"], d2["minus_B_F_dev1"]]
        baseline = {k: reports[k]["minus_B_F"] for k in BASELINES}
        resolved = technical and complete and row["active"]
        beats = resolved and min(split) > 0 and significant(row)
        result["groups"][g] = dict(**row, dev2=split[0], dev1=split[1], resolved=resolved,
                                   beats_displacement=beats, baseline_minus_B_F=baseline,
                                   useful=beats and min(baseline.values()) > 0)
    return result, oof
