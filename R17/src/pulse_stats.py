"""Post hoc R17 last-question-position interventions on 48 deep parents.

Only anonymous paired parent scores leave this program. The optional first-token
audit uses actual emitted IDs with a validated vocabulary, never a six-way argmax.
"""
import argparse
import json
from pathlib import Path

import stats17 as st
from stats17 import np, require

ARMS = tuple(("00 Wnative 01 11 all_in all_out one_in one_out head_in head_out "
              "head_in_ctrl head_out_ctrl head_in_wrong head_out_wrong").split())
BASE = {"all": "00", "one": "01", "head": "01"}
PAIRS = [("11", "00"), ("11", "01")]
for group, bg in BASE.items():
    PAIRS.extend([(group+"_in", bg), ("11", group+"_out")])
for suffix in ("ctrl", "wrong"):
    PAIRS.extend([("head_in", "head_in_"+suffix), ("head_out_"+suffix, "head_out"),
                  ("head_in_"+suffix, "01"), ("11", "head_out_"+suffix)])
CONTRASTS = ("A", "A_focus", "A_focus_shift", "A_logit", "A_logit_focus",
             "A_logit_focus_shift", "acc", "pred")
SINGLES = ("invalid", "unstopped", "focus_on", "focus_off", "focus_shift_on",
           "focus_shift_off", "focus_native_to_pred", "focus_shift_native", "top_tie")


def first_tokens(path, truth):
    """Use renderer candidate IDs in local value order, never inferred strings."""
    def skipped(reason):
        return None, dict(available=False, reason=reason)
    vocab, stops, ids = {}, set(), {}
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            pid = row["pid"]
            vals = truth[pid]["values"]
            tok, direct = row.get("tokens"), row.get("candidate_ids")
            if (not isinstance(tok, list) or len(tok) != 3 or
                    any(not isinstance(seq, list) or not seq or
                        any(type(k) is not int or k < 0 for k in seq) for seq in tok)):
                return skipped("emitted token IDs absent or malformed")
            if (not isinstance(direct, list) or len(direct) != 6 or
                    any(type(k) is not int or k < 0 for k in direct)):
                return skipped("missing or malformed candidate IDs")
            for v, k in zip(vals, direct):
                if vocab.setdefault(v, k) != k:
                    return skipped("candidate IDs disagree")
            for seq, answer, done in zip(tok, row["answers"], row["stopped"]):
                if done:
                    stops.add(seq[-1])
                if done and len(seq) == 2 and answer in vals and vocab[answer] != seq[0]:
                    return skipped("one-token decoded answer disagrees with renderer ID")
            ids[pid, row["arm"], row["r"], row["w"]] = [s[0] for s in tok]
    if len(vocab) != 6 or len(set(vocab.values())) != 6:
        return skipped("no one-to-one six-token vocabulary")
    if stops.intersection(vocab.values()):
        return skipped("stop and candidate IDs overlap")
    first = {}
    for pid, t in truth.items():
        inv = {vocab[v]: i for i, v in enumerate(t["values"])}
        first[pid] = {}
        for a in ARMS:
            y = np.empty((6, 6, 3), dtype=np.int8)
            for r, perm in enumerate(st.PERMS):
                for w in range(6):
                    ts = ids[pid, a, r, w]
                    if a in ("00", "Wnative"):
                        key = (pid, a, r, 0) if a == "00" else (pid, a, 0, w)
                        if ts != ids[key]:
                            return skipped("inconsistent reused first tokens")
                    y[r, w] = [inv.get(ts[e], -1) for e in perm]
            first[pid][a] = y
    return first, dict(available=True, mapping="renderer candidate_ids in local value order",
                       check="bijection, no stop overlap, all mapped emissions maximize recorded six scores",
                       other="First emitted ID outside this vocabulary is a miss. No forced six-way decoding.")


class Pulse:
    val, rate = st.Parent.val, st.Parent.rate

    def __init__(self, p, first):
        self.values, self.counts, self.ratios = {}, {}, set()
        self.on = st.WW == p.focus
        self.shift = np.roll(self.on, -1, axis=-1)
        self.focus = p.focus
        require(self.on.sum() == self.shift.sum() == 36 and
                not (self.on & self.shift).any(), "focus layout")
        for a in ARMS:
            for name in CONTRASTS + SINGLES:
                key = a+"."+name
                self.values[key] = p.values[key]
                if key in p.counts:
                    self.counts[key] = p.counts[key]
        self.contrasts("", CONTRASTS)
        self.joints("", p.y)
        if first is not None:
            for a in ARMS:
                y, complete = first[a], p.y[a]
                k = "first."+a+"."
                pred, hit = y == st.WW, y == p.focus
                self.val(k+"A", pred.astype(float) - .5*((y >= 3) & ~pred))
                self.val(k+"A_focus", hit[self.on].mean()-hit[~self.on].mean())
                self.val(k+"A_focus_shift", hit[self.shift].mean()-hit[~self.shift].mean())
                self.rate(k+"pred", pred)
                self.rate(k+"acc", y == st.RR)
                self.rate(k+"outside", y < 0)
                self.rate(k+"pred_only", pred & (complete != st.WW))
                self.rate(k+"complete_pred_only", ~pred & (complete == st.WW))
                self.rate(k+"focus_only", (hit & (complete != p.focus))[self.on])
                self.rate(k+"complete_focus_only", (~hit & (complete == p.focus))[self.on])
                for name in ("A", "A_focus", "acc", "pred"):
                    self.val("first_minus_complete."+a+"."+name,
                             self.values[k+name]-self.values[a+"."+name])
            self.contrasts("first.", ("A", "A_focus", "A_focus_shift", "pred", "acc"))
            self.joints("first.", first)
            for name in [g+"."+e for g in BASE for e in ("joint", "joint_both")] + \
                        ["head.strict", "head.strict_both"]:
                self.val("first_minus_complete."+name, self.values["first."+name]-self.values[name])

    def contrasts(self, prefix, fields):
        for a, b in PAIRS:
            for name in fields:
                self.val(prefix+a+"-"+b+"."+name,
                         self.values[prefix+a+"."+name]-self.values[prefix+b+"."+name])

    def joints(self, prefix, y):
        right = {a: v == st.RR for a, v in y.items()}
        pred = {a: v == st.WW for a, v in y.items()}
        native, source = right["00"], right["Wnative"]
        joints = {}
        for group, bg in BASE.items():
            i, o = group+"_in", group+"_out"
            mask = np.ones_like(self.on) if group == "all" else self.on
            key = prefix+group+"."

            def rate(name, event, where=mask):
                self.rate(key+name, event[where])

            def report(name, event):
                rate(name, event)
                rate(name+"_both", event & source)
                self.rate(key+"any_"+name, [event[mask].any()])
                self.rate(key+"any_"+name+"_both", [(event & source)[mask].any()])

            origin = native & right[bg]
            broken = origin & pred["11"]
            induced = broken & pred[i]
            joint = induced & right[o]
            joints[group] = joint
            rate("background", origin)
            rate("break", broken)
            rate("break_both", broken & source)
            rate("induced", origin & pred[i])
            rate("break_induced", induced)
            rate("break_restored", broken & right[o])
            rate("break_suppressed_other", broken & ~pred[o] & ~right[o])
            report("joint", joint)
            # As in summary_heads, reverse counts new errors during blocking.
            rate("reverse", origin & right["11"] & pred[o])
            rate("reverse_both", origin & right["11"] & pred[o] & source)
            rate("damage", origin & right["11"] & ~right[o])
            rate("in_reverses", native & pred[bg] & right[i])
            rate("unmoved", broken & right[i] & pred[o])
            alts = []
            for s in (1, 2):
                alt = np.roll(st.WW, -s, axis=-1)
                a = origin & (y["11"] == alt) & (y[i] == alt) & right[o]
                rate("alt"+str(s), a)
                alts.append(a.astype(float))
            self.val(key+"joint_net", (joint.astype(float)-.5*(alts[0]+alts[1]))[mask])
            if group != "head":
                continue
            ctrl = right["head_in_ctrl"] & pred["head_out_ctrl"]
            wrong = right["head_in_wrong"] & pred["head_out_wrong"]
            inert = right[i] & pred[o]
            strict = joint & ctrl
            report("strict", strict)
            report("strict_wrong_unchanged", strict & wrong)
            report("ctrl_instead", broken & pred["head_in_ctrl"] & right["head_out_ctrl"] & inert)
            report("wrong_instead", broken & pred["head_in_wrong"] & right["head_out_wrong"] & inert)
            report("ctrl_joint", broken & pred["head_in_ctrl"] & right["head_out_ctrl"])
            report("wrong_joint", broken & pred["head_in_wrong"] & right["head_out_wrong"])
            for label in ("ctrl", "wrong"):
                ia, oa = "head_in_"+label, "head_out_"+label
                rate(label+"_break_induced", broken & pred[ia])
                rate(label+"_break_restored", broken & right[oa])
                rate(label+"_reverse", origin & right["11"] & pred[oa])
            hit, moved = y[i] == self.focus, y["head_in_wrong"] == self.focus
            rate("shifted_wrong_only", origin & ~hit & moved, self.shift)
            rate("shifted_original_only", origin & hit & ~moved, self.shift)
            rate("aligned_original_only", origin & hit & ~moved)
            rate("aligned_wrong_only", origin & ~hit & moved)
            # Both recipients observed in the same 3-question pair, not pooled.
            follows = (origin & hit & ~moved & np.roll(origin & ~hit & moved, 1, axis=-1))
            back = (origin & moved & ~hit & np.roll(origin & hit & ~moved, 1, axis=-1))
            rate("follow_shift", follows)
            rate("reverse_shift", back)
            report("joint_one", joint & joints["one"])
            report("joint_one_all", joint & joints["one"] & joints["all"])
            report("strict_one_all", strict & joints["one"] & joints["all"])
        self.rate(prefix+"one.joint_all", (joints["one"] & joints["all"])[self.on])


def evaluate(truth_file, obs_file, *, draws=st.DRAWS, seed=st.SEED):
    truth, obs, arms, natural = st.read_inputs(truth_file, obs_file)
    ids = sorted(truth)
    require(not natural and set(arms) == set(ARMS), "expected all fourteen pulse arms with scores")
    require(len(ids) == len({t["cluster"] for t in truth.values()}) == 48,
            "expected 48 distinct paired parents")
    first, token_info = first_tokens(obs_file, truth)
    parents = [st.Parent(truth[p], obs.pop(p), arms, False) for p in ids]
    if first is not None:
        for pid, p in zip(ids, parents):
            for a in ARMS:
                y, z = first[pid][a], p.z[a]
                # Any emitted candidate must be at least tied among all six.
                if np.any((y >= 0) & (st.at(z, y.clip(0)) != z.max(-1))):
                    first, token_info = None, dict(available=False, reason="candidate score inconsistency")
                    break
            if first is None:
                break
    rows = [Pulse(p, None if first is None else first[pid]) for pid, p in zip(ids, parents)]
    metrics, contrasts = st.infer(rows, list(range(len(ids))), draws=draws, seed=seed)
    summary = dict(
        analysis="Post hoc within the existing deep subset. All intervals descriptive and unadjusted.",
        n_parents=48, n_clusters=48, n_conditions=48*108, n_focus=48*36, arms=list(ARMS),
        bootstrap=dict(draws=draws, seed=seed, method="paired parent percentile 95%",
                       degenerate="constant or collapsed intervals do not establish a direction"),
        first_token=token_info,
        convention=dict(
            units="Fractions except logit differences. Multiply fractions by 100 for percentage points.",
            counts="Pooled events over the fixed grid, not independent samples. any_ counts parents.",
            score="A is aligned minus mean other competitor hits. A_focus uses a fixed value on 36 vs 72 cells.",
            logit="A_logit uses competitor minus true candidate logit. A_focus_shift maps i to writer row i+1 mod 3.",
            sign="a-b always means a minus b. For induction use in minus background, for blocking use 11 minus out.",
            default="Complete exact stripped stopped answers. Unfinished and invalid generations stay in denominators.",
            first="first. repeats endpoints using emitted token one. first_minus_complete. is first minus full.",
            design="all uses all 108 cells with background 00. one and head use 36 aligned cells with background 01.",
            origin="00 and background correct. break adds 11 reaching the specified wrong value.",
            joint="break plus in giving the same wrong value and out giving truth on this cell. _both adds Wnative correct.",
            strict="head joint with control in correct and control out giving the same error. wrong_unchanged adds this requirement for wrong-query controls.",
            reverse="origin and 11 correct but out now gives the predicted error. damage allows any new error.",
            alternatives="alt1/2 replace the predicted value in both 11 and in by a cyclic competitor. joint_net subtracts their mean.",
            instead="ctrl_instead or wrong_instead require the other intervention to close the loop while target in is correct and target out gives the error.",
            shift="follow_shift requires both recipients originally correct in 00 and 01. Only old gets focal error under head_in and only new under head_in_wrong among that pair. reverse_shift reverses both.",
            overlap="joint_one and joint_one_all are intersections with other pulse loops on the same 36 focal cells. strict_one_all also requires ctrl unchanged."),
        metrics=metrics)
    return summary, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary, contrasts = evaluate(args.truth, args.observations)
    args.output.mkdir(parents=True, exist_ok=True)
    st.write_once(args.output/"contrasts.json", contrasts)
    st.write_once(args.output/"summary.json", summary)
    print(json.dumps(dict(parents=summary["n_parents"], first=summary["first_token"]["available"],
                          joint={g: summary["metrics"][g+".joint"]["num"] for g in BASE})))


if __name__ == "__main__":
    main()
