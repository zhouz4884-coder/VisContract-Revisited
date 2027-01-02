"""R17 supplementary head diagnostics, using only completed CPU-readable outputs.

python -B src/summary_heads.py out/Q/deep formal/deep_truth.jsonl new_dir
Every estimate starts with one value per independent parent. Associations
and crossed endpoint intersections are descriptive, with no head selection.
"""
import argparse
import hashlib
import json
from pathlib import Path

import stats17 as st
from stats17 import require
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_seal(root, truth, arms, n):
    """Use worker and formal manifests when transported with the rows."""
    if not (root/"complete.json").is_file():
        return None, None
    seal = read(root/"complete.json")
    require(seal["sha"] == sha(root/"observations.jsonl") and seal["n"] == n
            and sorted(seal["arms"]) == sorted(arms), "worker seal mismatch")
    tag, panel = seal["tag"], seal["panel"]
    require(tag in ("Q", "E", "L") and panel in
            ("deep", "letter", "image", "blank", "number", "offset", "offset_same",
             "boxquery", "xfer"), "unexpected model or panel")
    f = truth.parent/("lock_L.json" if tag == "L" else "lock.json")
    if not f.is_file():
        return seal, None
    require(sha(f) == seal["lock"], "wrong formal lock")
    lock = read(f)
    spec = lock["panels"][panel]
    require(spec["truth"] == sha(truth) and spec["prediction"] == seal["pred"]
            and spec["arms"] == seal["arms"] and spec["n"] == n, "wrong panel")
    m = lock["models"][tag]
    return seal, (m["layer"], m["heads"], m["controls"])


def checked(record, n):
    require(record["ok"] is True and record["invalid"] == 0 and record["n"] == n,
            "invalid diagnostic or wrong cell count")
    require(all(type(v) in (float, int) and np.isfinite(v) and
                0 <= record[k] <= v for k, v in record["limits"].items()),
            "failed recorded numerical bounds")


class Measures:
    """Small interface to stats17.infer, keeping only anonymous scalars."""
    val, rate = st.Parent.val, st.Parent.rate

    def __init__(self):
        self.values, self.counts, self.ratios = {}, {}, set()
        self.rho, self.peaks = {}, {}

    def geometry(self, geometry):
        for role, field in (("target", "heads"), ("control", "control")):
            g = geometry[field]
            n = 6 * len(g["heads"])
            checked(g, n)
            require(abs(g["A_fixed"] + g["A_feedback"] - g["A_live"]) <= 1.e-9,
                    "local query decomposition failed")
            pre = role + "."
            for k in ("A_fixed", "A_live", "A_feedback", "A_cast_proxy",
                      "fro", "cast_proxy_fro", "fp64_floor"):
                self.val(pre+k, g[k])
            for k in g["limits"]:
                self.peaks[pre+k] = g[k]
            # A valid rho belongs to one reader/head matrix. The frozen
            # worker retained counts and parent means, never pooled matrices.
            valid = g["rho_valid"]
            require(g["rank1_bound"] == .5 and 0 <= g["above_rank1_raw"] <= valid <= n
                    and 0 <= g["above_rank1"] <= g["rho_cast_valid"] <= valid,
                    "inconsistent rank support")
            for k in ("rho_valid", "rho_cast_valid", "above_rank1_raw", "above_rank1"):
                require(type(g[k]) is int, "invalid cell count")
                self.counts[pre+k] = g[k], n
                self.val(pre+k, g[k]/n)
            for k in ("rho", "rho2"):
                v = g[k]
                require((valid == 0 and v is None) or
                        (valid > 0 and v is not None and -1.-1.e-9 <= v <= 1.+1.e-9
                         and (k == "rho" or v >= 0)), "invalid rank mean")
                self.rho[pre+k] = v
        for k in ("A_fixed", "A_live", "A_feedback", "A_cast_proxy", "fro",
                  "above_rank1_raw", "above_rank1", "rho_valid", "rho_cast_valid"):
            self.val("target-control."+k, self.values["target."+k] - self.values["control."+k])
        for k in ("rho", "rho2"):
            a, b = self.rho["target."+k], self.rho["control."+k]
            self.rho["target-control."+k] = None if a is None or b is None else a - b

    def patches(self, patches, local):
        require(set(patches) == (set(st.GEO) if local else set()), "incomplete edits")
        means = ("source_norm", "score_norm", "delta_norm", "tv", "mass0", "mass1", "changed_heads")
        for arm, rows in patches.items():
            require(len(rows) == 6, "six readers expected")
            for v in rows:
                checked(v, 18)
                require(v["mode"] == ("fixed" if arm.endswith("_fixed") else "free")
                        and v["replay_err"] == 0, "wrong edit mode or replay")
            for k in means:
                self.val(arm+"."+k, [v[k] for v in rows])
            for k in ("score_cast_err", "mass_err", "cast_mass_err", "replay_err", "bias_abs"):
                self.peaks[arm+"."+k] = max(v[k] for v in rows)
        for arm in ("induce", "block") if local else ():
            for other in (arm+"_ctrl", arm+"_fixed", arm+"_wrong"):
                for k in means:
                    self.val(arm+"-"+other+"."+k, self.values[arm+"."+k] - self.values[other+"."+k])
            # The control copies the proposed shift at each location. The
            # recipient's BF16 cast and change in attention can still differ.
            require(all(a["source_norm"] == b["source_norm"]
                        for a, b in zip(patches[arm], patches[arm+"_ctrl"])),
                    "control did not receive equal source shifts")

    def answers(self, p, local):
        v, f = p.values, p.focus
        on = st.WW == f
        shifted = np.roll(on, -1, axis=-1)
        require(on.sum() == shifted.sum() == 36 and not (on & shifted).any(),
                "wrong focal layout")
        hit, right = {k: y == f for k, y in p.y.items()}, p.correct
        native, ten = right["00"], hit["10"]
        def rate(name, event, mask=on):
            self.rate(name, event[mask])

        # All denominators are fixed in advance. Invalid answers, including
        # unstopped strings, are retained on both sides of every comparison.
        for arm in ("00", "10", "11") + (st.GEO if local else ()):
            for metric in ("A_focus", "A_logit_focus", "A_focus_shift", "A_logit_focus_shift"):
                self.val(arm+"."+metric, v[arm+"."+metric])
            rate(arm+".on", hit[arm])
            rate(arm+".off", hit[arm], ~on)
            rate(arm+".native_to_focus", native & hit[arm])
        u = native & ten
        rate("10.both_to_focus", p.both & ten)
        rate("10.changed_on", p.y["10"] != p.y["00"])
        rate("10.changed_off", p.y["10"] != p.y["00"], ~on)
        rate("10.damage_off", native & ~right["10"], ~on)
        self.rate("parent.any_10_native_to_focus", [u[on].any()])
        self.rate("parent.any_10_answer_change", [(p.y["10"] != p.y["00"]).any()])
        self.rate("parent.positive_10", [v["10.A_focus"] > 1.e-12])
        if not local:
            return
        for a, b in (("induce", "00"), ("induce_fixed", "00"),
                     ("induce", "induce_ctrl"), ("induce", "induce_wrong"),
                     ("induce_wrong", "00"), ("10", "block"), ("10", "block_fixed"),
                     ("block_ctrl", "block"), ("block_wrong", "block"),
                     ("10", "block_wrong"), ("10", "block_ctrl")):
            for k in ("A_focus", "A_logit_focus", "A_focus_shift", "A_logit_focus_shift"):
                self.val(a+"-"+b+"."+k, v[a+"."+k] - v[b+"."+k])
        for suffix in ("", "_ctrl", "_fixed", "_wrong"):
            i, b = "induce"+suffix, "block"+suffix
            rate(i+".gain", ~hit["00"] & hit[i])
            rate(i+".loss", hit["00"] & ~hit[i])
            rate(i+".damage_off", native & ~right[i], ~on)
            rate(i+".focus_from_truth_off", native & hit[i], ~on)
            rate(i+".shift_from_truth", native & hit[i], shifted)
            rate(b+".suppressed", ten & ~hit[b])
            rate(b+".suppressed_other", ten & ~hit[b] & ~right[b])
            rate(b+".restored", ten & right[b])
            rate(b+".native_path", u & right[b])
            rate(b+".reverse_to_focus", right["10"] & hit[b])
            rate(b+".damage", right["10"] & ~right[b])
            rate(b+".damage_off", right["10"] & ~right[b], ~on)
            rate(b+".restored_off", ten & right[b], ~on)
            rate(b+".shift_suppressed", ten & ~hit[b], shifted)
        joint = u & hit["induce"]
        recovered = joint & right["block"]
        strict = recovered & right["induce_ctrl"] & hit["block_ctrl"]
        rate("joint.ten_induced", joint)
        rate("joint.suppressed", joint & ~hit["block"])
        rate("joint.restored", recovered)
        rate("joint.strict", strict)
        rate("joint.strict_both", strict & p.both)
        rate("joint.strict_wrong_unchanged", strict & right["induce_wrong"] & hit["block_wrong"])
        rate("joint.ctrl_instead", u & hit["induce_ctrl"] & right["block_ctrl"]
             & right["induce"] & hit["block"])
        rate("joint.reverse", native & right["10"] & hit["block"])
        rate("joint.fixed", u & hit["induce_fixed"] & right["block_fixed"])
        rate("joint.target_suppression_only", u & ~hit["block"] & hit["block_ctrl"])
        rate("joint.ctrl_suppression_only", u & hit["block"] & ~hit["block_ctrl"])
        # Each writer has one twin that keeps the focal record in the
        # same row while swapping the remaining two. This is a second
        # induction on a native background, not an unblock operation.
        where = np.argmax(st.PERMS == f-3, axis=1)
        twin = (where[None, :] == where[:, None]) & ~np.eye(6, dtype=bool)
        require((twin.sum(1) == 1).all(), "missing twin writer")
        other = twin.argmax(1)
        rate("joint.restored_twin_induced", recovered & hit["induce"][:, other])
        rate("joint.strict_twin_induced", strict & hit["induce"][:, other])
        rate("joint.shifted_wrong_only", native & ~hit["induce"] & hit["induce_wrong"], shifted)
        for event in ("joint.ten_induced", "joint.restored", "joint.strict", "joint.strict_both"):
            self.rate("parent.any_"+event, [self.values[event] > 0])


def interval(samples, draws):
    size = int(samples.size)
    ci = np.quantile(samples, [.025, .975]).tolist() if size else None
    return dict(ci95=ci, valid_draws=size,
                degenerate=size != draws or ci is None or ci[1]-ci[0] <= 1.e-14)


def supported(values, boot):
    """Equal parent weights for means defined on a subset. Missing is not zero."""
    x = np.array(values, dtype=float)
    ok = np.isfinite(x)
    d = boot @ ok.astype(float)
    use = d > 0
    nums = boot @ np.where(ok, x, 0.)
    return dict(mean=float(x[ok].mean()) if ok.any() else None, support=int(ok.sum()),
                **interval(nums[use]/d[use], len(boot)))


def association(x, y, boot):
    """Descriptive Pearson r. Never assign a slope to a constant variable."""
    a, b = x > 1.e-12, y > 1.e-12
    counts = dict(both_positive=int((a & b).sum()), geometry_only=int((a & ~b).sum()),
                  endpoint_only=int((~a & b).sum()), neither_positive=int((~a & ~b).sum()))
    r, samples = None, np.empty(0)
    if np.ptp(x) > 1.e-12 and np.ptp(y) > 1.e-12:
        u, v = (x-x.mean())/x.std(), (y-y.mean())/y.std()
        r = float(np.clip(np.mean(u*v), -1., 1.))
        ux, vy, xx, yy, xy = (boot @ np.column_stack((u, v, u*u, v*v, u*v))).T
        vx, vy2 = xx-ux**2, yy-vy**2
        use = (vx > 1.e-12) & (vy2 > 1.e-12)
        samples = np.clip((xy-ux*vy)[use] / np.sqrt(vx[use]*vy2[use]), -1., 1.)
    return dict(r=r, parents=len(x), **counts, **interval(samples, len(boot)))


def evaluate(root, truth_file, *, draws=st.DRAWS, seed=st.SEED):
    root, truth_file = Path(root), Path(truth_file)
    truth, obs, arms, natural = st.read_inputs(truth_file, root/"observations.jsonl")
    ids = sorted(truth)
    require(not natural and {"00", "10", "11", "Wnative"} <= set(arms),
            "this panel has no single-token crossed geometry")
    require(len({t["cluster"] for t in truth.values()}) == len(ids),
            "expected one independent cluster per geometry parent")
    local = bool(set(st.GEO) & set(arms))
    require(not local or set(st.GEO) <= set(arms), "incomplete local arm grid")
    seal, locked = check_seal(root, truth_file, arms, len(ids))
    selection, rows = locked, []
    for pid in ids:
        require(Path(pid).name == pid and not any(c in pid for c in "/\\:"),
                "invalid parent filename")
        diag = read(root/"rows"/(pid+".json"))["diag"]
        g = diag["geometry"]
        h, c = g["heads"]["heads"], g["control"]["heads"]
        sel = (diag["layer"], h, c)
        require(type(sel[0]) is int and sel[0] >= 0 and h and len(h) == len(c)
                and len(set(h+c)) == len(h+c) and all(type(i) is int and i >= 0 for i in h+c),
                "invalid CAL target and control selection")
        if selection is None:
            selection = sel
        require(sel == selection, "CAL selection mismatch")
        x = Measures()
        x.geometry(g)
        x.patches(diag["patches"], local)
        p = st.Parent(truth[pid], obs.pop(pid), arms, False)
        x.answers(p, local)
        rows.append(x)
    metrics, raw = st.infer(rows, list(range(len(rows))), draws=draws, seed=seed)
    boot = st.draws_matrix(len(rows), draws, seed)
    values = {k: np.asarray(v) for k, v in raw["metrics"].items()}
    rank_means = {k: [r.rho[k] for r in rows] for k in rows[0].rho}
    for key, v in rank_means.items():
        metrics[key] = supported(v, boot)
    peaks = {k: max(r.peaks[k] for r in rows) for k in rows[0].peaks}
    # Effects are oriented so a positive value is an induction or a
    # reduction on block. Wrong-query comparisons use the shifted address.
    endpoints = ["10.A_focus", "10.A_logit_focus"]
    if local:
        for arm in ("induce-00", "induce-induce_ctrl", "10-block", "block_ctrl-block",
                    "induce_wrong-00", "10-block_wrong"):
            for kind in ("A_focus", "A_logit_focus"):
                endpoints.append(arm+"."+kind+("_shift" if "wrong" in arm else ""))
    associations = {}
    for label in ("target", "target-control"):
        for term in ("A_fixed", "A_live", "A_feedback"):
            key = label+"."+term
            associations[key] = {y: association(values[key], values[y], boot) for y in endpoints}
    groups = {}
    outcomes = ["target.A_fixed", "target.A_feedback", "target.A_live", "10.A_focus",
                "10.A_logit_focus"]
    if local:
        outcomes += ["induce-00.A_focus", "10-block.A_focus", "induce-induce_ctrl.A_focus",
                     "block_ctrl-block.A_focus"]
    for k in ("parent.any_10_native_to_focus", "parent.any_10_answer_change", "parent.positive_10"):
        groups[k] = {state: {key: supported(np.where(values[k] == flag, values[key], np.nan), boot)
                             for key in outcomes}
                     for state, flag in (("yes", 1), ("no", 0))}
    report = dict(
        n_parents=len(ids), n_on=36*len(ids), n_off=72*len(ids), local=local,
        model=seal["tag"] if seal else None, panel=seal["panel"] if seal else None,
        worker_checked=seal is not None, lock_checked=locked is not None,
        layer=selection[0], heads=selection[1], controls=selection[2],
        bootstrap=dict(seed=seed, draws=draws, unit="whole independent parent",
                       ci="ordinary paired percentile 95%, exploratory and unadjusted",
                       undefined="omit undefined draws, flag collapsed or incomplete intervals"),
        interpretation=dict(
            design="CAL selection fixed before scoring. No pooling of panels or models.",
            geometry="A_live = A_fixed + A_feedback on arm 10. Feedback depends on the native reference.",
            rank="Per reader/head, before aggregation. rho and rho2 average valid cells within parent, then equally across supported parents. No individual matrices were retained.",
            rank_counts="Fractions over all reader/head cells. above_rank1_raw uses rho2 > .5 + 1e-12. above_rank1 also allows a conservative scalar rounding proxy, not a measured replay bound.",
            edits="source_norm is proposed score L2. score_norm uses applied scores. delta_norm is pre-o_proj head-output L2. tv and candidate mass sum over edited heads. No post-projection norm was recorded.",
            controls="Equal copied score shifts before recipient rounding do not ensure equal weight or output changes. Fixed mass refers to the FP32 weights.",
            answers="Complete stopped answers. Invalid and unfinished answers stay in denominators. A_focus = focal hit rate on 36 aligned cells minus rate on 72 others.",
            direction="Induction starts from 00. Block starts from 10. The wrong-query contrast uses row (i+1) modulo 3. All score and behavior comparisons use the same parent.",
            joint="Out of all 36 aligned cells. ten_induced requires native correct and both 10 and induce to give the specified error. restored also requires block correct. strict adds induce_ctrl correct and block_ctrl still giving the error.",
            joint_extensions="strict_both adds writer-native correct. strict_wrong_unchanged adds induce_wrong correct and block_wrong still giving the error. twin_induced reuses a different writer with the focal record on the same row under native induction, not sequential rescue.",
            harm="Suppression includes other errors. Restored means truth. Damage means correct to any noncorrect response. Off-target denominators are 72.",
            association="Pearson r and sign overlap of paired parent estimates. Positive uses >1e-12. Descriptive associations and outcome-defined groups do not identify causal mediation.",
            grouping="any_10_native_to_focus uses aligned cells. any_10_answer_change compares all 108 categorical answers, not token strings. positive_10 tests positive focal alignment."),
        metrics=metrics, checks_max=peaks, associations=associations, response_groups=groups)
    # Restrict public data to derived, anonymous parent statistics.
    # No parent IDs, prompts, per-cell responses, candidate strings or logits.
    public = dict(metrics=raw["metrics"] | rank_means,
                  denominators={k: [r.counts[k][1] for r in rows] for k in rows[0].counts})
    return report, public


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("truth", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    summary, public = evaluate(args.panel, args.truth)
    args.output.mkdir(parents=True, exist_ok=True)
    st.write_once(args.output/"heads_parents.json", public)
    st.write_once(args.output/"heads.json", summary)
    print(json.dumps({k: summary[k] for k in ("n_parents", "local", "layer", "lock_checked")}))


if __name__ == "__main__":
    main()
