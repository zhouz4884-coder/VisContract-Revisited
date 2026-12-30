"""Public R13/F01 replay. Run with python -B public_recompute.py.

Requires NumPy, pandas and the three adjacent stat13 modules. Rebuilds the
statistical decision from anonymous scores and numerical audits. It does not
perform inference, reconstruct labels or validate private execution receipts.
Only the released inverse-permutation design is supported.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import tempfile

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STATS = ROOT / "stats"
OUTPUTS = STATS / "results"
JSON_FILES = ("verdict.json", "contrasts.json", "predictions.json", "precision.json")
CSV_FILES = ("paired.csv", "paired_contrasts.csv", "plot_data.csv", "prediction_oof.csv")
ID = ["model", "j", "arm"]
MODELS = "BENMQ"
PAGES = {(m, j) for m in MODELS for j in range(48)}


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    return pd.read_csv(path, dtype={"arm": str}, float_precision="round_trip")


def verify_manifest():
    manifest = read(ROOT / "sha256.json")
    required = {Path(__file__).name, "stat13.py", "stat13_core.py", "stat13_predict.py",
                "cells.json", "predictors.json", "checks/summary.json", "stats/sensitivity.json"}
    required.update("stats/" + name + ".csv" for name in
                    ("arm_data", "predictors", "timing", "tie_reversal", "gather_replay", "kl_and_forks"))
    required.update("stats/results/" + name for name in JSON_FILES + CSV_FILES)
    assert required <= set(manifest), sorted(required - set(manifest))
    for rel, digest in manifest.items():
        path = (ROOT / rel).resolve()
        assert ROOT in path.parents and not Path(rel).is_absolute(), rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, rel


def same(a, b, name):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), name
        for key in a:
            same(a[key], b[key], name + "/" + key)
    elif isinstance(a, list):
        assert len(a) == len(b), name
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, name + "/" + str(i))
    elif isinstance(a, float):
        assert math.isclose(a, b, abs_tol=1.e-8, rel_tol=1.e-7), (name, a, b)
    else:
        assert type(a) is type(b) and a == b, (name, a, b)


def compare_csv(a, b):
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False,
                                  rtol=1.e-7, atol=1.e-8)


def eta_ok(entry):
    keys = {"00", "01", "10", "11"}
    assert set(entry["values"]) == set(entry["totals"]) == keys
    passed = True
    for key in keys:
        pair = entry["totals"][key]
        num, den = pair["num"], pair["den"]
        assert math.isfinite(num) and math.isfinite(den) and num >= 0 and den >= 0
        if den == 0:
            passed = False
            continue
        value = num / den  # The stored denominator already includes the factor of two.
        assert math.isclose(value, entry["values"][key], rel_tol=1.e-10, abs_tol=1.e-12)
        passed = passed and value >= .20
    assert passed is entry["pass"]
    return passed


def design(core):
    audit = read(ROOT / "checks" / "summary.json")
    controls = {}
    expected = set()
    for members in core.GROUPS.values():
        ordered = any(audit[m]["cal"]["Q"]["trigger"] for m in members)
        arms = set(core.ARMS) | ({"Q"} if ordered else set())
        for m in members:
            controls[m] = {}
            for end in "LH":
                assert eta_ok(audit[m]["cal"]["eta"][end]), ("not inverse", m, end)
                controls[m][end] = eta_ok(audit[m]["dev"]["eta"][end])
            expected.update((m, j, a) for j in range(48) for a in arms)
    cells = [tuple(row) for row in read(ROOT / "cells.json")]
    assert len(cells) == len(expected) and set(cells) == expected
    return expected, controls


def inputs(cells, metrics):
    raw = table(STATS / "arm_data.csv")
    rows = raw.set_index(ID, verify_integrity=True).sort_index()
    aliases = {(m, j, a) for m, j in PAGES for a in ("CL", "CH")}
    assert set(rows.index) == cells | aliases
    for end in "LH":
        control = rows.xs("C" + end, level="arm")[list(metrics)]
        inverse = rows.xs(end * 2 + "I", level="arm")[list(metrics)]
        compare_csv(control, inverse)
    np.testing.assert_allclose(rows.U, np.minimum(rows["first"], rows.second), rtol=0, atol=1.e-10)
    actual = raw.loc[~raw.arm.isin(["CL", "CH"])]
    np.testing.assert_allclose(actual.soft, np.minimum(actual.soft1, actual.soft2),
                               rtol=0, atol=1.e-10)
    timing = table(STATS / "timing.csv").set_index(ID[:2], verify_integrity=True)
    assert set(timing.index) == PAGES
    assert (timing.bytes12 > 0).all() and timing.bytes12.equals(timing.bytes21)
    features = pd.DataFrame(read(ROOT / "predictors.json"))
    features_csv = table(STATS / "predictors.csv")
    ordered = lambda f: f.set_index(ID[:2], verify_integrity=True).sort_index().sort_index(axis=1)
    compare_csv(ordered(features), ordered(features_csv))
    gather = table(STATS / "gather_replay.csv").set_index(ID, verify_integrity=True)
    expected = {(m, j, a) for m in MODELS for j in (0, 1, 24, 25)
                for a in ("LLH", "HHL", "LLI", "HHI")}
    assert set(gather.index) == expected and np.isfinite(gather.change).all()
    technical = bool((gather.change == 0).all())
    return raw, features, technical


def intervals(scores, core):
    combined = {"FA": {}, "FM": {}}
    for group, members in core.GROUPS.items():
        avg = scores.loc[scores.model.isin(members)].groupby(["j", "arm"]).U.mean().unstack().sort_index()
        families, _ = core.task_contrasts({key: col.to_numpy() for key, col in avg.items()})
        for f in combined:
            combined[f].update({group + "." + k: x for k, x in families[f].items()})
    assert len(combined["FA"]) == 6 and len(combined["FM"]) == 22
    return {f: core.family(block)["rows"] for f, block in combined.items()}


def reverse_ties(rows, controls, core):
    """Replicate the original simultaneous sensitivity check for each reversal."""
    rev = table(STATS / "tie_reversal.csv")
    assert not rev.duplicated(ID + ["side"]).any()
    assert set(rev.side) <= {"both", "L", "H"} and set(rev.arm) <= {"LLH", "HHL", "LLI", "HHI"}
    assert np.isfinite(rev.change).all()
    assert (rev.loc[rev.arm.isin(["LLH", "HHL"]), "side"] == "both").all()
    base = intervals(rows, core)
    audit = {}

    def flags(x):
        return [x["mean"] > 0, x["dev2"] >= 0, x["dev1"] >= 0,
                core.significant(x), core.significant(x, "lo", 2.)]

    for side in ("both", "L", "H"):
        alt = rows.set_index(ID, verify_integrity=True).copy()
        for t in rev.itertuples(index=False):
            # LLH only uses H order. HHL only uses L order.
            shared = t.side == "both" and (t.arm, side) in (("LLH", "H"), ("HHL", "L"))
            if t.side != side and not shared:
                continue
            alt.at[(t.model, t.j, t.arm), "U"] += t.change
            if t.arm in ("LLI", "HHI"):
                alt.at[(t.model, t.j, "C" + t.arm[0]), "U"] += t.change
        assert alt.U.between(-1.e-10, 100 + 1.e-10).all()
        test = intervals(alt.reset_index(), core)
        for family, names in (("FA", ("g_L", "g_H", "LLH-CL")), ("FM", ("22-CH",))):
            for group, members in core.GROUPS.items():
                for name in names:
                    key = group + "." + name
                    a, b = base[family][key], test[family][key]
                    delta = b["mean"] - a["mean"]
                    sensitive = flags(a) != flags(b) or abs(delta) >= 2.
                    if sensitive:
                        for m in members:
                            controls[m]["H" if name in ("g_H", "22-CH") else "L"] = False
                            if name == "g_H":
                                controls[m]["L"] = False
                    audit[side + "." + key] = dict(before=flags(a), after=flags(b),
                                                   delta=delta, sensitive=sensitive)
    same(read(STATS / "sensitivity.json"), audit, "sensitivity")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the audit checks.")
    verify_manifest()
    idx=read(ROOT / "evidence_index.json")
    for rel,want in {**idx["code"], **idx["original_hashes"]}.items():
        if rel in ("main.receipt.json","predictions.lock.json","protocol.lock.json"):
            continue
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()==want, rel
    import stat13
    import stat13_core as core

    cells, controls = design(core)
    raw, features, technical = inputs(cells, stat13.METRICS)
    reverse_ties(raw, controls, core)
    with tempfile.TemporaryDirectory(prefix="r13-public-") as temp:
        out = Path(temp)
        result = stat13.run(raw, features, controls, out, technical=technical)
        for name in JSON_FILES:
            same(read(OUTPUTS / name), read(out / name), name)
        for name in CSV_FILES:
            compare_csv(table(OUTPUTS / name), table(out / name))
    print("PASS", len(cells), "model-page conditions, inverse controls, three tie reversals,",
          "FA/FB/FS/FM, 50,000 prediction refits, decision", result["followup"])


if __name__ == "__main__":
    main()
