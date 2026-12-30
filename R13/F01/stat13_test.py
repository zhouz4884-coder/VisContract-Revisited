"""Run with python -B stat13_test.py. Synthetic panels only, no data reads."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import stat13 as entry
import stat13_core as core
import stat13_predict as pred


def mock():
    rng = np.random.default_rng(130013)
    scores, features = [], []
    for model in entry.MODELS:
        for j in range(core.N):
            shift = rng.uniform(-5, 5)
            low_gain = rng.uniform(-2, 18)
            raw = dict(LLL=40, LLH=40 + low_gain, LHL=41, LHH=49, HLL=45, HLH=51, HHL=42,
                       HHH=52, R=50, S=46, LLI=40, HHI=43, CL=40, CH=43)
            raw["21"] = 50
            if model != "Q":
                raw["Q"] = 50
            u = {k: v + shift + rng.uniform(-.5, .5) for k, v in raw.items()}
            features.append(dict(model=model, j=j, B_F=u["LLH"] - u["LLL"], d2=.1,
                                 top1=rng.random(), KL_in=rng.normal()))
            for arm, score in u.items():
                scores.append(dict(model=model, arm=arm, j=j, U=score, soft=score, first=score, second=score + 2,
                                   cut1=0., cut2=0., KL=1 - score / 100))
    flags = {m: {"L": m != "B", "H": True} for m in entry.MODELS}
    return pd.DataFrame(scores).sample(frac=1., random_state=101), pd.DataFrame(features), flags


def expect_error(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid data accepted")


def check_intervals():
    # Independent direct indexing, instead of count-weighted matrix products.
    rng = np.random.default_rng(core.SEED)
    ids = rng.integers(0, 24, (50000, 48), dtype=np.int64)
    ids[:, 24:] += 24
    np.testing.assert_array_equal(ids, core.indices())
    x = rng.normal(size=(48, 3))
    natural = {str(j): x[:, j] for j in range(3)}
    f = core.family({**natural, "constant": np.repeat(.7, 48), "batches": np.repeat([.1, .8], 24)})
    assert f["n_active"] == 3
    for k in ("constant", "batches"):
        assert f["rows"][k]["lo"] is None and not core.significant(f["rows"][k])
    sigma = np.stack([v[ids].mean(axis=1) for v in natural.values()], axis=1)
    q = np.quantile((np.abs(sigma - x.mean(axis=0)) / sigma.std(axis=0, ddof=1)).max(axis=1), .95)
    core.exact(q, f["q"])
    for k in natural:
        row = f["rows"][k]
        core.exact(row["ordinary"], np.quantile(sigma[:, int(k)], [.025, .975]))
        core.exact(row["lo"], x[:, int(k)].mean() - q * sigma[:, int(k)].std(ddof=1))
    assert not core.equivalent(dict(active=True, lo=-2., hi=1.))
    assert not core.equivalent(dict(active=True, lo=-1., hi=2.))
    assert not core.significant(dict(active=True, lo=0.))
    assert not core.significant(dict(active=True, hi=2.), "hi", 2.)
    plan = core.precision(dict(active=True, mean=2., sd_parent=10.), 2.5)
    assert plan["simultaneous"]["n_halfwidth_lt2"] == 158
    assert plan["simultaneous"]["n_equivalent80"] is None
    return dict(n_active=f["n_active"], q=f["q"])


def check_refit():
    rng = np.random.default_rng(99991)
    y = rng.normal(size=48)
    features = {k: rng.normal(size=48) for k in pred.FEATURES}
    features["d2"] = np.full(48, .1)
    features["top1"] = np.repeat([.2, .8], 24)
    values, seen = pred.refit_errors(y, features)
    assert values.shape == (50001, len(pred.METHODS))
    core.exact(values[:, 1], values[:, -2])
    core.exact(values[:, 2], values[:, -2])
    errors = []
    for r in (0, 1, 100, 2048, 50000):
        ids = np.arange(48) if r == 0 else core.indices()[r - 1]
        folds = []
        for train, test in ((ids[:24], ids[24:]), (ids[24:], ids[:24])):
            fitted = []
            for k, x in features.items():
                if np.ptp(x[train]) == 0:
                    fitted.append(np.full(24, y[train].mean()))
                else:
                    design = np.column_stack((np.ones(48), x))
                    beta, *_ = np.linalg.lstsq(design[train], y[train], rcond=None)
                    fitted.append(design[test] @ beta)
            fitted.extend([np.zeros(24), np.full(24, y[train].mean()), np.full(24, np.median(y[train]))])
            prediction = np.column_stack(fitted)
            if r == 0:
                core.exact(seen[test], prediction)
            folds.append(np.abs(y[test, None] - prediction).mean(axis=0))
        errors.append(float(np.max(np.abs(np.mean(folds, axis=0) - values[r]))))
    assert max(errors) < 1e-12
    return dict(n_refits=50000, independent_lstsq_max_abs_error=max(errors))


def capture(_, files):
    for name, data in files.items():
        if isinstance(data, pd.DataFrame):
            assert data.to_csv(index=False)
        else:
            json.dumps(data, allow_nan=False)
    capture.payload = files


def check_pipeline():
    rows, features, flags = mock()
    expect_error(lambda: entry._table(rows.iloc[1:]))
    expect_error(lambda: entry._table(pd.concat([rows, rows.iloc[:1]])))
    expect_error(lambda: entry._table(rows.assign(split="DEV1")))
    expect_error(lambda: entry._table(rows.loc[~((rows.model == "B") & (rows.arm == "Q"))]))
    expect_error(lambda: entry._controls({**flags, "Q": {"L": "false", "H": True}}))
    with patch.object(entry, "_write", capture):
        verdict = entry.run(rows, features, flags, None)
        files = capture.payload
        primary = files["contrasts.json"]
        assert len(files["paired.csv"]) == len(rows)
        assert len(files["paired_contrasts.csv"]) == 48 * 7
        assert len(files["prediction_oof.csv"]) == 48 * 5
        fam = primary["families"]
        assert [fam[f]["n_planned"] for f in core.FAMILIES] == [6, 10, 27, 22]
        assert not verdict["groups"]["G"]["FA"] and verdict["groups"]["Q"]["FA"]
        assert verdict["groups"]["G"]["shape_flip"] and verdict["groups"]["Q"]["shape_flip"]
        assert verdict["followup"]["technique"] == "R"
        assert all(verdict["prediction"][g]["useful"] for g in core.GROUPS)
        assert all(not verdict["groups"][g]["practical_to_noninferior"] for g in core.GROUPS)
        independent = rows.pivot(index=["model", "j"], columns="arm", values="U")
        diff = (independent.LLH - independent.LLL).unstack("model")
        for g, members in core.GROUPS.items():
            observed = diff.loc[:, list(members)].mean(axis=1)
            row = fam["FA"]["rows"][g + ".g_L"]
            core.exact(observed.mean(), row["mean"])
            core.exact(observed.iloc[:24].mean(), row["dev2"])
            core.exact(observed.iloc[24:].mean(), row["dev1"])
            if g == "G":
                for m in members:
                    core.exact(diff.loc[:, [n for n in members if n != m]].values.mean(),
                               row["drop_model"][m]["mean"])
            else:
                assert row["drop_model"] is None

        aux = {g: primary["groups"][g]["sensitivity"] for g in core.GROUPS}
        _, valid = entry._controls(flags)
        def choose(tech=True):
            return core.decide(fam, valid, aux, tech)
        assert choose(False)["followup"]["action"] == "REPAIR"
        fam["FS"]["rows"]["Q.T-12"]["lo"] = 1.
        fam["FS"]["rows"]["Q.21-T"]["hi"] = 1.
        assert choose()["followup"]["technique"] == "T"
        for row in fam["FS"]["rows"].values():
            row["active"] = False
        assert choose()["followup"] == dict(action="EQUAL_LENGTH", groups=["Q"])
        aux["Q"]["soft"]["g_H"].update(dev1=-1., dev2=-1.)
        assert choose()["groups"]["Q"]["U_only"]
        fam["FA"]["rows"]["Q.g_H"]["dev2"] = -.1
        assert choose()["followup"]["action"] == "STOP"
        append = rows.loc[rows.arm.isin(["HHL", "HLH", "R", "21"])].copy()
        append["arm"] = append.arm.map({"HHL": "Pr", "HLH": "Xr", "R": "D12", "21": "D21"})
        append["U"] += np.random.default_rng(21).normal(0, .1, len(append))
        panel = pd.concat([rows, append])
        eq = entry.equal_length(panel, ["Q"], None)
        free = entry.donor_free(panel, "R", None)
        assert eq["family"]["n_planned"] == 4 and eq["groups"]["Q"]["preserved_both"]
        assert free["family"]["n_planned"] == 8 and all(z["supported"] for z in free["groups"].values())
        expect_error(lambda: entry.equal_length(rows, ["Q"], None))
    return dict(synthetic_scores=len(rows), produced_tables=list(files), branches_checked=4,
                primary_widths=[fam[f]["n_planned"] for f in core.FAMILIES])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O so assertions are active")
    report = dict(synthetic_only=True, real_measurements=False, fingerprint=core.SHA,
                  intervals=check_intervals(), prediction=check_refit(), pipeline=check_pipeline())
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    Path(__file__).with_suffix(".json").write_text(encoded, encoding="utf-8")
    print(encoded)
