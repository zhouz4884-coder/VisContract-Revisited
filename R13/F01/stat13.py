"""R13 revision 2 statistical entry points. No filesystem reads or auto-discovery.

run(rows, features, controls, outdir) receives only the *unsealed* 5 × 48 panel.
The caller verifies the CAL arm lock, both implementations, score paths, control
construction and runtime audits before passing technical=True. CL and CH are
already averaged within each model and parent if the CAL choice was random.
Equal-length and donor-free addenda have independent exploratory outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from stat13_core import (
    ARMS, DRAWS, EPS, FAMILIES, GROUPS, HALF, N, PRIORITY, SEED, SHA,
    decide, equivalent, family, need, precision, significant, summary, task_contrasts, vec,
)
from stat13_predict import FEATURES, predict

MODELS = tuple(m for members in GROUPS.values() for m in members)
METRICS = ("U", "soft", "first", "second", "cut1", "cut2", "KL")
SPLIT = np.array(["DEV2"] * HALF + ["DEV1"] * HALF)
RESAMPLING = dict(seed=SEED, draws=DRAWS, index_sha256=SHA, parent_order="DEV2(24), DEV1(24)",
                  simultaneous="95% max absolute centered bootstrap deviation / column bootstrap SD",
                  ordinary="95% marginal bootstrap percentile", win_tie_epsilon=EPS)


def _write(outdir, files):
    """Only write to a new destination or new filenames. Never replace an old result."""
    if outdir is None:
        return
    p = Path(outdir)
    p.mkdir(exist_ok=True, parents=True)
    for name in files:
        need(not (p / name).exists(), "preserve existing analysis, choose a fresh destination", name)
    payloads = {name: (data.to_csv(index=False, lineterminator="\n") if isinstance(data, pd.DataFrame)
                       else json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
                for name, data in files.items()}
    for name, content in payloads.items():
        with (p / name).open("x", encoding="utf-8", newline="") as f:
            f.write(content)


def _validate(data, cols, keys, models):
    need(isinstance(data, pd.DataFrame) and data.columns.is_unique, "unique DataFrame columns required")
    need(set(cols).issubset(data), "missing columns", sorted(set(cols) - set(data)))
    need(set(data.model) == set(models), "model set", sorted(models))
    need(data.loc[:, keys].notna().all().all() and not data.duplicated(keys).any(), "invalid or repeated key", keys)
    need(pd.api.types.is_integer_dtype(data.j.dtype) and data.j.between(0, N - 1).all(), "out-of-range j")
    if "split" in data:
        need((data.split.to_numpy() == SPLIT[data.j.to_numpy(dtype=int)]).all(), "DEV2 then DEV1 only")


def _table(rows):
    keys = ["model", "j", "arm"]
    cols = [*keys, *METRICS]
    _validate(rows, cols, keys, MODELS)
    panel = rows.loc[:, cols].copy()
    panel.loc[:, "arm"] = panel.arm.astype(str)
    need(not panel.duplicated(keys).any(), "arm identity collision after string conversion")
    for k in METRICS:
        panel[k] = pd.to_numeric(panel[k], errors="raise").astype(float)
    need(np.isfinite(panel.loc[:, METRICS].to_numpy()).all(), "missing or nonfinite scores")
    need(panel.U.between(-EPS, 100 + EPS).all() and panel.KL.min() >= -1e-6, "invalid U/KL units")
    panel["split"] = SPLIT[panel.j.to_numpy(dtype=int)]
    panel = panel.sort_values(keys, ignore_index=True)
    by_model = {}
    for m, md in panel.groupby("model", sort=False):
        arms = set(md.arm)
        base = {*ARMS, "CL", "CH"}
        need(arms in (base, base | {"Q"}), "missing or unexpected arm", m, sorted(arms ^ base))
        need(len(md) == N * len(arms), "incomplete arm/parent panel", m)
        by_model[m] = {c: {k: vec(v[c]) for k, v in md.groupby("arm", sort=True)} for c in METRICS}
        by_model[m]["nkl"] = {k: -v for k, v in by_model[m]["KL"].items()}
    for g, members in GROUPS.items():
        need(all(by_model[m]["U"].keys() == by_model[members[0]]["U"].keys() for m in members),
             "Q must be uniform within a CAL-locked group", g)
    return panel, by_model


def _features(frame, by_model):
    _validate(frame, ["model", "j", *FEATURES[:-1]], ["model", "j"], MODELS)
    need(len(frame) == len(MODELS) * N, "incomplete prediction panel")
    features = {}
    for m, f in frame.sort_values("j").groupby("model"):
        kl = by_model[m]["KL"]
        features[m] = {k: pd.to_numeric(f[k], errors="raise").to_numpy(dtype=float, na_value=np.nan)
                       for k in FEATURES[:-1]}
        features[m]["KL_out"] = kl["LLL"] - kl["LLH"]
    return features


def _combine(blocks, members):
    keys = blocks[members[0]].keys()
    need(all(blocks[m].keys() == keys for m in members), "unaligned keys")
    return {k: np.mean([vec(blocks[m][k]) for m in members], axis=0) for k in keys}


def _drop(blocks, members, key):
    if len(members) == 1:
        return None
    return {m: _points(np.mean([vec(blocks[n][key]) for n in members if n != m], axis=0))
            for m in members}


def _points(v):
    return dict(mean=float(v.mean()), dev2=float(v[:HALF].mean()), dev1=float(v[HALF:].mean()))


def _paired(scope, name, families):
    return pd.DataFrame(dict(scope=scope, name=name, j=np.arange(N), split=SPLIT,
                             **{f + "." + k: v for f, block in families.items() for k, v in block.items()}))


def _plot(scope, name, f, block):
    fields = ("mean", "dev2", "dev1", "wins", "ties", "losses", "positive_per_parent",
              "negative_per_parent", "lo", "hi", "active", "loo_min", "loo_max")
    return [dict(scope=scope, name=name, family=f, contrast=k, ordinary_lo=row["ordinary"][0],
                 ordinary_hi=row["ordinary"][1], **{field: row[field] for field in fields})
            for k, row in block.items()]


def _outcomes(metrics):
    """Observed arm summaries and signs for orthogonal diagnostics of all three FA differences."""
    arms = {a: {k: _points(metrics[k][a]) for k in METRICS} for a in metrics["U"]}
    aux = {}
    for metric in ("soft", "nkl", "first", "second", "cut1", "cut2"):
        families, _ = task_contrasts(metrics[metric])
        aux[metric] = {k: summary(x) for k, x in families["FA"].items()}
    return dict(arms=arms, sensitivity=aux)


def _controls(controls):
    need(set(controls) == set(MODELS), "all control validity flags required")
    for m in MODELS:
        need(all(isinstance(controls[m][end], (bool, np.bool_)) for end in "LH"),
             "explicit Boolean control flags only", m)
    detail = {m: {end: bool(controls[m][end]) for end in "LH"} for m in MODELS}
    group = {g: {end: all(detail[m][end] for m in members) for end in "LH"}
             for g, members in GROUPS.items()}
    return detail, group


def run(rows, features, controls, outdir, *, technical=True):
    """Analyze a complete panel once. Return the verdict, including the sole allowed follow-up."""
    need(type(technical) is bool, "technical must be an audited Boolean")
    flags, group_flags = _controls(controls)
    panel, scores = _table(rows)
    features_by_model = _features(features, scores)
    models, grouped, plotted, paired = {}, {}, [], []
    statistics = dict(resampling=RESAMPLING, models={}, groups={}, families={})
    for m in MODELS:
        u = scores[m]["U"]
        models[m], diag = task_contrasts(u)
        descriptives = {}
        for f, block in {**models[m], "descriptive": diag}.items():
            descriptives[f] = family(block, joint=False)["rows"]
            plotted.extend(_plot("model", m, f, descriptives[f]))
        statistics["models"][m] = dict(**_outcomes(scores[m]), descriptive=descriptives)
        paired.append(_paired("model", m, {**models[m], "descriptive": diag}))
    for g, members in GROUPS.items():
        metrics = {c: _combine({m: scores[m][c] for m in members}, members) for c in (*METRICS, "nkl")}
        grouped[g], diag = task_contrasts(metrics["U"])
        desc = family(diag, joint=False)["rows"]
        statistics["groups"][g] = dict(**_outcomes(metrics), descriptive=desc)
        plotted.extend(_plot("group", g, "descriptive", desc))
        paired.append(_paired("group", g, {**grouped[g], "descriptive": diag}))
    planning = dict(
        interpretation="Equal two-stratum total paired parent counts using observed unstratified paired SD. "
                       "Normal approximation with DEV critical values held fixed. Marginal 80% planning for "
                       "each individual contrast, not joint power. Equivalence uses conservative two-tail "
                       "allocation. Null means inactive or assumed mean outside the target region. "
                       "No independent parents used or reserved by this calculation.",
        families={})
    for f in FAMILIES:
        combined = {g + "." + k: v for g in GROUPS for k, v in grouped[g][f].items()}
        block = family(combined)
        planning["families"][f] = {}
        for key, row in block["rows"].items():
            g, k = key.split(".", 1)
            row["drop_model"] = _drop({m: models[m][f] for m in GROUPS[g]}, GROUPS[g], k)
            planning["families"][f][key] = precision(row, block["q"])
            plotted.extend(_plot("group", g, f, {k: row}))
        statistics["families"][f] = block
    aux = {g: statistics["groups"][g]["sensitivity"] for g in GROUPS}
    verdict = decide(statistics["families"], group_flags, aux, technical)
    targets = {m: models[m]["FA"]["g_L"] for m in MODELS}
    prediction, oof = predict(targets, features_by_model, technical)
    prediction["resampling"] = RESAMPLING
    verdict["prediction"] = prediction["groups"]
    verdict["controls_by_model"] = flags
    verdict["Q_run"] = {g: "Q-12" in grouped[g]["FS"] for g in GROUPS}
    verdict["resampling"] = RESAMPLING
    verdict["n_parents"] = N
    verdict["n_independent"] = 0
    for g in GROUPS:
        diag = statistics["groups"][g]["descriptive"]
        verdict["groups"][g]["opposite_sign_fraction"] = diag["opposite_sign"]["mean"]
        verdict["groups"][g]["P_T_negative_22_X_positive_fraction"] = diag["low_negative_high_positive"]["mean"]
    _write(outdir, {
        "contrasts.json": statistics, "precision.json": planning, "predictions.json": prediction,
        "paired.csv": panel, "paired_contrasts.csv": pd.concat(paired, ignore_index=True),
        "plot_data.csv": pd.DataFrame(plotted), "prediction_oof.csv": pd.DataFrame(oof),
        "verdict.json": verdict})
    return verdict


def _extra(rows, groups, arm_pairs):
    need(len(groups) and len(set(groups)) == len(groups) and set(groups) <= set(GROUPS), "bad groups")
    models = [m for g in groups for m in GROUPS[g]]
    requested = {x for a, b in arm_pairs.values() for x in (a, b)}
    x = rows.loc[rows.model.isin(models) & rows.arm.isin(requested)].copy()
    _validate(x, ["model", "j", "arm", "U"], ["model", "j", "arm"], models)
    need(len(x) == len(models) * N * len(requested) and x.U.between(-EPS, 100 + EPS).all(),
         "incomplete exploratory panel")
    paired, contrasts, indiv = [], {}, {}
    for m in models:
        means = x.loc[x.model == m].pivot(index="j", columns="arm", values="U").sort_index()
        values = {k: vec(means[a]) - vec(means[b]) for k, (a, b) in arm_pairs.items()}
        contrasts[m] = values
        indiv[m] = family(values, joint=False)["rows"]
        paired.append(_paired("model", m, {"extra": values}))
    joint = {}
    for g in groups:
        values = _combine(contrasts, GROUPS[g])
        paired.append(_paired("group", g, {"extra": values}))
        joint.update({g + "." + k: v for k, v in values.items()})
    block = family(joint)
    for key, row in block["rows"].items():
        g, k = key.split(".", 1)
        row["drop_model"] = _drop(contrasts, GROUPS[g], k)
    result = dict(exploratory=True, resampling=RESAMPLING, groups={}, models=indiv, family=block)
    return result, pd.concat(paired, ignore_index=True)


def equal_length(rows, groups, outdir, *, technical=True):
    """Use only the already selected groups. No additions to FA/FB/FS/FM."""
    need(type(technical) is bool, "technical audit")
    pairs = {"22-Pr": ("HHH", "Pr"), "Xr-R": ("Xr", "R"), "Pr-P": ("Pr", "HHL"), "Xr-X": ("Xr", "HLH")}
    result, table = _extra(rows, groups, pairs)
    result.update(action="EQUAL_LENGTH", technical_valid=technical)
    for g in groups:
        a, b = (result["family"]["rows"][g + "." + k] for k in ("22-Pr", "Xr-R"))
        result["groups"][g] = dict(
            positive_22_Pr=technical and significant(a), positive_Xr_R=technical and significant(b),
            preserved_both=technical and significant(a) and significant(b),
            equivalent_22_Pr=technical and equivalent(a), equivalent_Xr_R=technical and equivalent(b),
            equivalent_both=technical and equivalent(a) and equivalent(b))
    _write(outdir, {"equal_length.json": result, "equal_length_paired.csv": table})
    return result


def donor_free(rows, technique, outdir, *, technical=True):
    """A single CAL-fitted rule across all five models, preserving both original arms.

    The caller checks equal cost including parameter bytes. Noninferiority against
    the original 21 is required in addition to the fitted opponent's comparison.
    """
    need(technique in PRIORITY and type(technical) is bool, "bad donor-free rule or audit")
    pairs = {"D12-12": ("D12", "LLL"), "D21-21": ("D21", "21"),
             "21-D12": ("21", "D12"), "D21-D12": ("D21", "D12")}
    result, table = _extra(rows, list(GROUPS), pairs)
    result.update(action="DONOR_FREE", technique=technique, technical_valid=technical)
    for g in GROUPS:
        a, b, c, d = (result["family"]["rows"][g + "." + k] for k in pairs)
        improved = technical and significant(a)
        original = technical and significant(c, "hi", 2.)
        matched = technical and significant(d, "hi", 2.)
        result["groups"][g] = dict(
            improves12=improved, improves21=technical and significant(b),
            hurts21=technical and significant(b, "hi"), noninferior_original21=original,
            noninferior_matched21=matched, equivalent_original21=technical and equivalent(c),
            equivalent_matched21=technical and equivalent(d), supported=improved and original and matched,
            surpasses_both=improved and significant(c, "hi") and significant(d, "hi"))
    _write(outdir, {"donor_free.json": result, "donor_free_paired.csv": table})
    return result
