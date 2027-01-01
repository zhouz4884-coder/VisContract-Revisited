"""R16 prospective physical-margin scoring, after both prediction and outcome locks.

python -B evalpred16.py INPUT_DIR {dev,xfer} RUN_DIR CAL_DIR [--output NEW_DIR]

RUN_DIR and CAL_DIR each contain observations.jsonl and predictions.lock.jsonl.
The model-side forecast never receives truth. This offline scorer may attach
truth to assess forecasted physical choices against actual short responses.
Hashes identify inputs. The run orchestrator must separately attest lock order.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from score16 import (Panel, code, digest, dump, layout, read_input, require, take,
                     transitions)
from _stat_core import DRAWS, NEAR, SEED, distribution, infer
import numpy as np


ARMS = ("N", "A", "G")
FORECASTS = ("vjp", "unembed", "shuffle", "random", "local")
FAMILY = ("zero_minus_vjp", "layout_minus_vjp")
PAIRINGS = (("A", "G"), ("N", "A"), ("N", "G"))


def numeric(obj, shape):
    a = np.asarray(obj)
    require(a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(),
            f"nonfinite, nonnumeric or wrong array shape, expected {shape}")
    return a.astype(np.float64, copy=False)


def cal_inputs(root):
    # CAL truth is never opened. The accepted manifest is pinned by read_input.
    path = root / "cal_inputs.jsonl"
    spec = json.loads((root / "manifest.json").read_bytes())["files"][path.name]
    require(digest(path) == spec["sha256"], "wrong calibration manifest")
    rows = [json.loads(r) for r in path.read_bytes().splitlines()]
    items = {r["id"]: r for r in rows}
    require(len(items) == len(rows) == spec["n"] == 192, "incomplete CAL cells")
    return items


def physical(keys, items):
    fq = np.asarray([items[k]["focus_questions"] for k in keys])
    fr = np.asarray([items[k]["focus_rows"] for k in keys])
    codes = code([[r[-2] for r in items[k]["second"].splitlines()] for k in keys])
    return fq, fr, take(codes, fr)


def read_locked(directory, items, keys, calibration=False):
    """Check coverage, physical order and identity before computing any metrics."""
    wanted = set(keys)
    pred_file = directory / "predictions.lock.jsonl"
    obs_file = directory / "observations.jsonl"
    sha = {p.name: digest(p) for p in (pred_file, obs_file)}
    forecasts, groups = {}, set()
    with pred_file.open("rb") as fp:
        for line in fp:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = rec["id"]
            require(key in wanted and key not in forecasts, "unknown or duplicate forecast")
            require(rec.get("status", "ok") == "ok", "failed prediction")
            require(set(FORECASTS) <= rec["pred"].keys(), "missing locked predictor")
            forecasts[key] = rec
    require(forecasts.keys() == wanted, "incomplete prediction lock")
    f0 = numeric([forecasts[k]["physical_N"] for k in keys], (len(keys), 2))
    delta = {m: numeric([[forecasts[k]["pred"][m][a] for a in ("A", "G")] for k in keys],
                        (len(keys), 2, 2)) for m in FORECASTS}
    rows = {a: {} for a in ARMS}
    with obs_file.open("rb") as fp:
        for line in fp:
            if not line.strip():
                continue
            rec = json.loads(line)
            arm = rec["arm"]
            if arm not in ARMS:
                continue
            key = rec["id"]
            require(key in items and key not in rows[arm], "unknown/duplicate observation")
            require(rec["status"] == "ok", "technical failure in paired observations")
            groups.add(tuple(rec[q] for q in ("model", "modality", "run_id")))
            z = numeric(rec["scores"], (4, 4))
            if key in wanted:
                for field in ("model", "modality", "run_id", "input_sha", "cand"):
                    if field in forecasts[key] and field in rec:
                        require(forecasts[key][field] == rec[field], f"wrong prediction {field}")
            if calibration:
                rows[arm][key] = z
            else:
                for field, typ in (("answers", str), ("first", str), ("stopped", bool)):
                    seq = rec[field]
                    require(isinstance(seq, list) and len(seq) == 4 and
                            all(type(x) is typ for x in seq), f"invalid {field}")
                rows[arm][key] = (rec["answers"], rec["stopped"], z, rec["first"],
                                  numeric(rec["outside"], (4,)))
    require(len(groups) == 1 and all(rows[a].keys() == items.keys() for a in ARMS),
            "expected a single run with complete N/A/G observations")
    fq, fr, digits = physical(keys, items)
    def extract(arm):
        z = np.asarray([rows[arm][k] if calibration else rows[arm][k][2] for k in keys])
        z = take(z, fq)
        t = np.arange(len(keys))
        return z[t, :, digits[:, 0]] - z[t, :, digits[:, 1]]
    observed = {a: extract(a) for a in ARMS}
    # physical_N may be computed by FP32 subtraction of the same stored logits.
    require(np.allclose(f0, observed["N"], rtol=2e-7, atol=1e-7), "physical N mismatch")
    return dict(delta=delta, f0=f0, observed=observed, group=groups.pop(), sha=sha,
                rows=rows, layout=fr[:, 0]*4+fr[:, 1])


def bd(f):
    return np.stack((f.mean(-1), (f[..., 0] - f[..., 1])/2), axis=-1)


def to_delta(y):
    """Invert [b_AN,d_AN,b_GA,d_GA] to the two independent N-relative shifts."""
    y = y.reshape(-1, 2, 2)
    z = np.stack((y[:, 0], y[:, 0]+y[:, 1]), axis=1)
    return np.stack((z[..., 0]+z[..., 1], z[..., 0]-z[..., 1]), axis=-1)


def controls(cal, test):
    """No truth, signs, held-out A/G or outcome-derived groupings are inputs."""
    native, arm_a, arm_g = (cal["observed"][a] for a in ARMS)
    y = np.column_stack([bd(arm_a-native), bd(arm_g-arm_a)])
    n = len(test["f0"])
    center = np.median(y, axis=0)
    row = {int(i): np.median(y[cal["layout"] == i], axis=0) for i in np.unique(cal["layout"])}
    require(len(row) == 6 and set(Counter(cal["layout"]).values()) == {32},
            "unbalanced CAL layout cells")
    fitted = dict(fixed=center.tolist(), layout={str(i): val.tolist() for i,val in row.items()})
    result = dict(zero=np.zeros((n, 2, 2)), fixed=to_delta(np.tile(center, (n, 1))),
                  layout=to_delta(np.stack([row[int(i)] for i in test["layout"]])))

    def x(data, baseline):
        if baseline == "margin":
            features = np.abs(data["f0"])
        else:
            delta = data["delta"]["local"]
            features = bd(delta[:, 1] - delta[:, 0])[:, 1:2]
        return np.column_stack([np.ones(len(features)), features])
    for baseline in ("margin", "head"):
        coef, _, rank, _ = np.linalg.lstsq(x(cal, baseline), y, rcond=None)
        result[baseline] = to_delta(x(test, baseline) @ coef)
        fitted[baseline] = dict(coef=coef.tolist(), rank=int(rank))
    return result, fitted


def count(mask):
    return int(np.count_nonzero(mask))


def ratio(a, b):
    return float(a/b) if b else None


def matrix(x, y):
    return transitions(x + 1, y + 1, 3)


def signs(pred, actual):
    def label(z):
        return np.where(np.abs(z) <= NEAR, 0, np.sign(z)).astype(np.int8)
    px, tx = label(pred), label(actual)
    valid, event = px != 0, tx != 0
    hit = count(valid & (px == tx))
    return dict(n=pred.size, exact=matrix(np.sign(pred), np.sign(actual)),
                thresholded=matrix(px, tx), called=count(valid), observed=count(event),
                same_nonzero=hit, opposite=count(px*tx < 0), false_call=count(valid & ~event),
                missed=count(~valid & event), both_near=count(~valid & ~event),
                precision=ratio(hit, count(valid)), recall=ratio(hit, count(event)),
                coverage=ratio(count(valid), pred.size),
                sign_agreement_all=ratio(count(px == tx), pred.size))


def coordinate(pred, actual):
    return dict(prediction=distribution(pred), observed=distribution(actual),
                abs_error=distribution(abs(actual - pred)), signs=signs(pred, actual))


def switches(x, y, u, v, truth):
    """Rows are predicted choices. Zero denotes a tie or a non-pair outcome.

    For a strict switch BOTH source and destination must lie in the pair.
    Net correctness changes also count outside/invalid/unstopped outcomes.
    """
    pred, obs = x*y < 0, u*v < 0
    hit = count(pred & obs & (y == v))
    wrongway = count(pred & obs & (y != v))
    change = (v == truth).astype(int) - (u == truth).astype(int)
    forecast = np.where(pred, np.where(y == truth, 1, -1), 0)
    return dict(n=x.size, predicted=count(pred), observed=count(obs),
                same_direction=hit, opposite=wrongway, false_alarm=count(pred & ~obs),
                missed=count(obs & ~pred), neither=count(~pred & ~obs),
                precision=ratio(hit, count(pred)), recall=ratio(hit, count(obs)),
                coverage=ratio(count(pred), x.size), unknown_source_or_dest=count(x*y == 0),
                outside_or_tie=count(u*v == 0),
                switch_direction=matrix(np.where(pred, y, 0), np.where(obs, v, 0)),
                gain_loss=matrix(forecast, change), actual_gain=count(change > 0),
                actual_loss=count(change < 0), actual_same=count(change == 0),
                forecast_gain=count(forecast > 0), forecast_loss=count(forecast < 0),
                gain_hit=count((forecast > 0) & (change > 0)),
                loss_hit=count((forecast < 0) & (change < 0)))


def actual_choices(panel):
    def convert(token):
        j = take(token, panel.i)
        return np.where(j == panel.physical[:, :1], 1,
                        np.where(j == panel.physical[:, 1:], -1, 0))
    return {a: dict(pair=np.sign(s["ell"]), first=convert(s["top"]), short=convert(s["pred"]))
            for a, s in panel.arms.items()}


def evaluate(panel, test, cal):
    actual = test["observed"]
    # Only locked N-state inputs enter the fitted controls.
    base, fitted = controls(cal, {k:test[k] for k in ("f0", "layout", "delta")})
    shifts = {**base, **{k:d for k,d in test["delta"].items() if k != "local"}}
    predicted = {name: dict(N=test["f0"], A=test["f0"]+z[:, 0], G=test["f0"]+z[:, 1])
                 for name,z in shifts.items()}
    choices = actual_choices(panel)
    truth = panel.sign[:, None] * np.array([[1, -1]])
    require(np.array_equal(truth, np.where(take(panel.y, panel.i) == panel.physical[:, :1], 1,-1)),
            "truth and physical order disagree")
    actual_d = bd(actual["G"] - actual["A"])[:, 1]
    local = test["delta"]["local"]
    local_raw = bd(local[:, 1] - local[:, 0])[:, 1]
    detail = {}
    columns = {}
    for name, f in predicted.items():
        d = bd(f["G"] - f["A"])[:, 1]
        columns[name+"_mae"] = panel.parent(abs(actual_d - d))
        scores = {}
        for before, after in PAIRINGS:
            # The locked A and G endpoints each have their own N-relative shift.
            pred = bd(f[after]-f[before])
            obs = bd(actual[after]-actual[before])
            x, y = np.sign(f[before]), np.sign(f[after])
            pair = {field: switches(x, y, choices[before][field], choices[after][field], truth)
                    for field in ("pair", "first", "short")}
            scores[after+before] = dict(b=coordinate(pred[:, 0], obs[:, 0]),
                                         d=coordinate(pred[:, 1], obs[:, 1]), switches=pair)
        scores["endpoint"] = {a: dict(
            b=coordinate(bd(f[a])[:, 0], bd(actual[a])[:, 0]),
            d=coordinate(bd(f[a])[:, 1], bd(actual[a])[:, 1]),
            choices={field: matrix(np.sign(f[a]), labels) for field, labels in choices[a].items()})
            for a in ("A","G")}
        detail[name] = scores
    for name in predicted:
        if name != "vjp":
            columns[name+"_minus_vjp"] = columns[name+"_mae"] - columns["vjp_mae"]
    vjp = predicted["vjp"]
    dd = bd(vjp["G"] - vjp["A"])[:, 1]
    mirror_d = bd(actual["N"])[:, 1].reshape(-1, 4)
    natural = (mirror_d[:, [2,3,0,1]] - mirror_d).ravel()
    slices = dict(agree=panel.agree, conflict=~panel.agree,
                  strict=panel.arms["N"]["mat"]["state"] == 0,
                  separated=panel.arms["N"]["mat"]["state"] == 1,
                  nonpositive_gamma=panel.arms["N"]["mat"]["state"] == 2)
    posthoc = {k: dict(n=count(mask), d=coordinate(dd[mask], actual_d[mask]),
                  short=switches(np.sign(vjp["A"][mask]),np.sign(vjp["G"][mask]),
                                 choices["A"]["short"][mask], choices["G"]["short"][mask],
                                 truth[mask])) for k,mask in slices.items()}
    aux = dict(head_raw_signs=signs(local_raw, actual_d), mirror_N_minus_N=distribution(natural),
               mirror_vs_intervention=signs(natural, actual_d), posthoc=posthoc)
    return fitted, predicted, choices, detail, columns, aux


def private_rows(path, panel, forecasts, choices):
    """Store both original query indices, including errors and non-events."""
    rows = []
    for i,key in enumerate(panel.keys):
        for pos in range(2):
            rec = dict(id=key, parent=panel.parents[i//8], question=int(panel.i[i,pos]),
                       focal_index=pos, digits=(panel.physical[i]+5).tolist(),
                       truth_sign=int(panel.sign[i]) * (1-2*pos),
                       n_m=float(panel.arms["N"]["mat"]["m"][i]),
                       n_gamma=float(panel.arms["N"]["mat"]["gamma"][i]),
                       actual_f={a:float(s["ell"][i,pos]) for a,s in panel.arms.items()},
                       observed={a:{k:int(y[i,pos]) for k,y in c.items()} for a,c in choices.items()},
                       forecast_f={m:[float(f[a][i,pos]) for a in ("A","G")]
                                   for m,f in forecasts.items()})
            rows.append(json.dumps(rec, allow_nan=False, separators=(",",":")))
    data = ("\n".join(rows)+"\n").encode()
    if path.exists():
        require(path.read_bytes() == data, "different prediction evidence already exists")
    else:
        with path.open("xb") as fp:
            fp.write(data)


def run(root, split, directory, cal_dir, *, output=None, sample="deep", draws=DRAWS):
    require(sample in ("deep","full") and draws > 0, "invalid sample or draw count")
    items, truth = read_input(root, split)
    keys, parents, strata, selected = layout(items, truth)
    if sample == "deep":
        require(len(selected) == 48, "unexpected deep parent count")
        keys = [keys[8*i+j] for i in selected for j in range(8)]
        parents, strata = [parents[i] for i in selected], [strata[i] for i in selected]
    cal_items = cal_inputs(root)
    cal = read_locked(cal_dir, cal_items, sorted(cal_items), calibration=True)
    test = read_locked(directory, items, keys)
    require(cal["group"][:2] == test["group"][:2], "model/modality differs from CAL")
    panel = Panel(keys, parents, strata, items, truth, test["rows"], ARMS)
    for arm in ARMS:
        require(np.array_equal(panel.arms[arm]["ell"], test["observed"][arm]),
                "physical margins disagree with scorer")
    fitted, predicted, choices, detail, columns, aux = evaluate(panel, test, cal)
    estimates = infer(columns, strata, draws=draws, seed=SEED, family=FAMILY, units_logit=columns)
    for key in FAMILY:
        estimates[key].pop("mde80", None)  # The primary H1-H3 critical value differs.
    passed = all(estimates[k]["direction"] == "positive" for k in FAMILY)
    for data, folder in ((test, directory), (cal, cal_dir)):
        for file, expected in data["sha"].items():
            require(digest(folder / file) == expected, "inputs changed during evaluation")
    summary = dict(split=split, sample=sample, group=test["group"], cal_group=cal["group"],
                   n_parents=len(parents), n_cells=len(keys), n_questions=2*len(keys),
                   sha=test["sha"], cal_sha=cal["sha"], draws=draws, seed=SEED, family=FAMILY,
                   estimates=estimates, within_panel_both_positive=passed,
                   calibration=fitted, predictors=detail, **aux,
                   definitions=dict(
                       target="Physical d_G-d_A, mean absolute error per parent over eight cells.",
                       inference="Positive = lower VJP MAE. Two family intervals at 97.5% each. "
                                 "Ordinary paired parent bootstrap primary, 12-stratum sensitivity.",
                       scope="No cross-backbone or new-template replication inferred here. "
                             "Verify lock chronology separately. Only two physical candidates predicted.",
                       axes="AN=A-N, GN=G-N, GA=G-A. Stored forecast_f endpoints are [A,G].",
                       matrix="Rows forecast, columns observed. Order [-1,0,+1]. For choices -1=c, "
                              "+1=a, 0=tie or outside pair. For changes 0=no strict switch. "
                              "For correctness -1=loss, 0=unchanged, +1=gain.",
                       switches="Forecast and observation both require strict opposite pair choices. "
                                "Precision and recall require matching direction. Actual short gains "
                                "and losses include invalid and unstopped answers as incorrect.",
                       near_abs=NEAR, near_rule="Signs report exact and thresholded. Choices use strict signs.",
                       quantiles=[0,.05,.25,.5,.75,.95,1],
                       cal_targets=["b_AN","d_AN","b_GA","d_GA"],
                       layout="CAL medians for each physical row pair, index 4*r+u (zero-based).",
                       fixed="CAL global medians. zero predicts identical N endpoints.",
                       head="CAL OLS on intercept and mean head D_G-D_N. Raw local sign also retained.",
                       margin="CAL OLS on intercept, |f_N+| and |f_N-|.",
                       natural="Descriptive mirror N minus recipient N in identical physical coordinates.",
                       posthoc="Truth, N m and Gamma only used in scoring. Counts include non-events."))
    target = output if output is not None else directory
    private = target / "private_statistics"
    private.mkdir(parents=True,exist_ok=True)
    private_rows(private / "prediction_rows.jsonl", panel, predicted, choices)
    dump(private / "prediction_parents.json", dict(parents=parents, strata=strata,
                                                  columns={k:v.tolist() for k,v in columns.items()}))
    dump(target / "prediction.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("split",choices=("dev","xfer"))
    p.add_argument("directory",type=Path)
    p.add_argument("cal_dir",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--sample",choices=("deep","full"),default="deep")
    a = p.parse_args()
    r = run(a.root, a.split, a.directory, a.cal_dir, output=a.output, sample=a.sample)
    print(json.dumps({k:r["estimates"][k] for k in FAMILY},allow_nan=False))
