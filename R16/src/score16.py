"""R16 offline inference. No model imports, network access or prediction code.

python -B score16.py INPUT_DIR {dev,xfer} RUN_DIR [--output NEW_DIR] [--paired OTHER_RUN]

Read only after the predictions and all planned paired observations are frozen.
Only primary.json and secondary.json are aggregate tables. Keep the entire
private_statistics subdirectory local, including the position counterexamples.
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np

from _stat_core import (CYCLES, DRAWS, IDX, NEAR, PRIMARY, SEED, aligned, distribution,
                        energy, infer, margins, match, row_standardize)


CORE = ("N", "W0", "Kswap", "Vswap", "A", "G")
STRONG = ("C4", "Row", "Digit", "Wrong")
DEEP = ("WR00", "WR10", "Unrel", "KVswap", "Kfocus", "Krest", "Kbox", "Kother",
        "Kself", "Knull", "Knorm", "Kearly", "Kmid", "Klate", "Restore", "Erase",
        "W0A", "W0G", "KswapA", "KswapG", "C4in", "C4out", "Qonly", "Konly", "QK",
        "Shuffle", "Random")
VOCABS = ("number", "letter")
DIGITS = "5678"
STATUS = ("recipient", "donor", "other_candidate", "invalid", "unstopped")


def require(condition, description):
    if not condition:
        raise ValueError(description)


def digest(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def dump(path, obj):
    data = (json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() == data:
        return
    with path.open("xb") as fp:
        fp.write(data)


def read_input(root, split):
    require(split in ("dev", "xfer"), "CAL is ineligible for inference")
    reference = Path(__file__).resolve().parents[1] / "protocol" / "expected_manifest.json"
    expected = json.loads(reference.read_bytes())
    require(expected == json.loads((root / "manifest.json").read_bytes()), "manifest mismatch")
    def checked(part):
        file = root / (split + "_" + part + ".jsonl")
        spec = expected["files"][file.name]
        data = file.read_bytes()
        require(hashlib.sha256(data).hexdigest() == spec["sha256"], "panel digest mismatch")
        records = [json.loads(r) for r in data.splitlines()]
        idx = {row["id"]: row for row in records}
        require(len(idx) == len(records) == spec["n"], "input duplicates or incomplete split")
        return idx
    items, truth = checked("inputs"), checked("truth")
    require(items.keys() == truth.keys(), "different input/truth sets")
    return items, truth


def layout(items, truth):
    """Validate true mirror IDs, preserve physical focus order, pair exactly eight cells."""
    grid = {}
    groups = {}
    for k, x in items.items():
        y, p = truth[k], x["parent"]
        r, u = x["focus_rows"]
        layer = f"{r}{u}_{int(y['control_swap'])}"
        require(groups.setdefault(p, layer) == layer and r < u, "invalid physical strata")
        grid[p, x["vocab"], y["s"], y["t"]] = k
    parents = sorted(groups)
    strata = [groups[p] for p in parents]
    require(len(grid) == len(items) == len(parents)*8, "duplicate or missing cells")
    require(len(set(strata)) == 12 and len(set(Counter(strata).values())) == 1, "unbalanced panel")
    by_layer = defaultdict(list)
    for p, layer in zip(parents, strata):
        by_layer[layer].append(p)
    deep = {p for members in by_layer.values() for p in members[:4]}
    keys = []
    for p, v, s, t in product(parents, VOCABS, (1, -1), (1, -1)):
        k, mirror = grid[p, v, s, t], grid[p, v, -s, t]
        x, y = items[k], truth[k]
        i, j = x["focus_questions"]
        expected = list(y["truth"])
        expected[i], expected[j] = expected[j], expected[i]
        require(sorted(y["truth"]) == list(DIGITS) and y["sign"] == s*t, "invalid answers")
        require(expected == truth[mirror]["truth"] and x["second"] == items[mirror]["second"],
                "mirror mismatch")
        keys.append(k)
    return keys, parents, strata, [i for i,p in enumerate(parents) if p in deep]


def read_observations(file, items, deep_keys, split):
    """Read only the required fields, rejecting partial arms and mixed run IDs."""
    rows, groups, skipped = defaultdict(dict), set(), Counter()
    with file.open("rb") as fp:
        for line in fp:
            if not line.strip():
                continue
            rec = json.loads(line)
            arm = rec["arm"]
            if arm not in CORE + STRONG + DEEP:
                skipped[arm] += 1
                continue
            key = rec["id"]
            require(key in items and key not in rows[arm], f"unknown/duplicate id in {arm}")
            require(rec["status"] == "ok", f"{arm} contains technical failures")
            groups.add(tuple(rec[f] for f in ("model", "modality", "run_id")))
            for name, typ in (("answers", str), ("stopped", bool), ("first", str)):
                q = rec[name]
                require(isinstance(q, list) and len(q) == 4 and all(type(a) is typ for a in q),
                        f"invalid {name} in {arm}")
            for name, shape in (("scores", (4, 4)), ("outside", (4,))):
                v = np.asarray(rec[name])
                require(v.shape == shape and v.dtype.kind in "iuf" and np.isfinite(v).all(),
                        f"invalid {name} in {arm}")
            rows[arm][key] = (rec["answers"], rec["stopped"], rec["scores"],
                              rec["first"], rec["outside"])
    require(len(groups) == 1 and set(CORE) <= rows.keys(), "mixed groups or missing core arms")
    for arm, by_id in rows.items():
        if arm in DEEP:
            require(split == "dev" and set(by_id) == deep_keys, f"{arm} deep sample differs")
        else:
            require(by_id.keys() == items.keys(), f"{arm} incomplete full panel")
    return groups.pop(), rows, dict(skipped)


def code(values):
    """A lexical candidate ID, or -1. Never coerce numbers or accept an answer alias."""
    return np.asarray([[DIGITS.index(v) if len(v) == 1 and v in DIGITS else -1
                        for v in row] for row in values], dtype=np.int8)


def take(array, cols):
    return array[np.arange(len(cols))[:, None], cols]


def counts(rows):
    return {k: int(np.count_nonzero(v)) for k, v in rows.items()}


def transitions(x, y, n):
    ij = n*x.astype(np.int64).ravel() + y.astype(np.int64).ravel()
    return np.bincount(ij, minlength=n*n).reshape(n, n).tolist()


def paired(x, y):
    """Always from x to y, successes gains/losses in the original matched denominator."""
    return dict(n=int(x.size), before=int(x.sum()), after=int(y.sum()),
                gain=int((~x & y).sum()), loss=int((x & ~y).sum()),
                both=int((x & y).sum()), neither=int((~x & ~y).sum()))


class Panel:
    def __init__(self, keys, parents, strata, items, truth, rows, arms):
        self.keys, self.parents, self.strata = keys, parents, strata
        self.i = np.asarray([items[k]["focus_questions"] for k in keys])
        self.j = np.asarray([[v for v in range(4) if v not in pair] for pair in self.i])
        self.y = code([truth[k]["truth"] for k in keys])
        self.donor = self.y.copy()
        self.donor[np.arange(len(keys))[:, None], self.i] = take(self.y, self.i)[:, ::-1]
        self.s, self.t = [np.asarray([truth[k][a] for k in keys]) for a in ("s", "t")]
        self.sign = self.s * self.t
        self.agree = self.sign > 0
        self.physical = np.where(self.agree[:, None], take(self.y, self.i), take(self.donor, self.i))
        physical_columns = code([[r[-2] for r in items[k]["second"].splitlines()] for k in keys])
        self.order = physical_columns
        focus_rows = np.asarray([items[k]["focus_rows"] for k in keys])
        require(np.array_equal(self.physical, take(self.order, focus_rows)),
                "physical coordinate mismatch")
        num = np.array([items[k]["vocab"] == "number" for k in keys])
        self.slices = {"all": np.ones(len(keys), bool), "agree": self.agree,
                       "conflict": ~self.agree, "number": num, "letter": ~num}
        self.by_pos = {v: np.repeat(np.asarray(strata) == v, 8) for v in sorted(set(strata))}
        self.arms = {a: self.score([rows[a][k] for k in keys]) for a in arms if a in rows}
        self.columns = {}
        self.logits = set()

    def score(self, entries):
        answer, stopped, scores, first, outside = zip(*entries)
        raw = [[v.strip() for v in row] for row in answer]
        stop, text, top = np.asarray(stopped), code(raw), code(first)
        z, ext = np.asarray(scores, float), np.asarray(outside, float)
        pred = np.where(stop, text, -1)
        good = pred == self.y
        donor = pred == self.donor
        status = np.select([~stop, good, donor, pred < 0], [4, 0, 1, 3], default=2)
        mat = match(z, self.y)
        f = take(z, self.i)
        a, c = self.physical.T
        r = np.arange(len(z))
        ell = f[r, :, a] - f[r, :, c]
        b = ell.mean(1)
        d = (ell[:, 0] - ell[:, 1])/2
        pair = self.sign*d - np.abs(b)
        focus_truth = take(self.y, self.i)
        true_score = f[r[:, None], np.arange(2), focus_truth]
        other = (IDX != a[:, None]) & (IDX != c[:, None])
        competitor = np.where(other[:, None, :], f, -np.inf).max(2)
        o4 = (true_score - competitor).min(1)
        ov = (true_score - np.maximum(competitor, take(ext, self.i))).min(1)
        min4, minv = np.minimum(pair, o4), np.minimum(pair, ov)
        require(np.allclose(min4, take(mat["gap"], self.i).min(1), atol=1.e-10, rtol=1.e-10),
                "focus-pair competing margin mismatch")
        std_m, std_g, _ = margins(aligned(row_standardize(z), self.y))
        strict = mat["gap"] > 0
        complete = top == self.y
        return dict(z=z, stop=stop, text=text, pred=pred, good=good, donor=donor, status=status,
                    strict=strict, first=complete, outside=ext, top=top, mat=mat, b=b, d=d,
                    signed_d=self.sign*d, pair=pair, o4=o4, ov=ov, min4=min4, minv=minv,
                    std_m=std_m.min(1), std_gamma=std_g, ell=ell, fg=take(good, self.i),
                    fd=take(donor, self.i), control=take(good, self.j),
                    fg_first=take(complete, self.i), fg_strict=take(strict, self.i))

    def raw(self, a, mask):
        return dict(focus_n=int(mask.sum())*2, **counts({k: a[k][mask] for k in
                    ("fg", "fd", "control", "fg_first", "fg_strict", "good", "stop")}))

    def describe(self, a):
        report = {label: self.raw(a, mask) for label, mask in self.slices.items()}
        for v, condition in product(VOCABS, ("agree", "conflict")):
            report[v+"_"+condition] = self.raw(a, self.slices[v] & self.slices[condition])
        report["position"] = {label: self.raw(a, mask) for label, mask in self.by_pos.items()}
        report["match"] = a["mat"]["counts"]
        report["format"] = counts(dict(stopped=a["stop"], valid=a["pred"] >= 0,
            stopped_non_candidate=a["stop"] & (a["text"] < 0),
            unstopped_candidate=~a["stop"] & (a["text"] >= 0),
            first_non_candidate=a["top"] < 0,
            first_non_candidate_strict=a["outside"] > a["z"].max(2),
            first_outside_tied=a["outside"] == a["z"].max(2),
            strict_four_wrong_or_tied=~a["strict"],
            strict_four_but_outside_first=a["strict"] & (a["top"] < 0),
            first_right_short_wrong=a["first"] & ~a["good"],
            first_wrong_short_right=~a["first"] & a["good"]))
        report["margins"] = {k: distribution(a[k]) for k in
                         ("b", "d", "signed_d", "pair", "o4", "ov", "min4", "minv", "std_m", "std_gamma")}
        report["pair_to_generation"] = {
            k: paired(a[k] > 0, a["fg"].all(1)) for k in ("pair", "min4", "minv")}
        components = dict(R=a["d"], T=a["signed_d"], A_s=a["d"]*self.s, A_t=a["d"]*self.t)
        ortho = {key: v.reshape(-1, 4).mean(1) for key, v in components.items()}
        ortho["worst"] = a["pair"].reshape(-1, 4).min(1)
        report["quartets"] = {k: distribution(v) for k, v in ortho.items()}
        report["quartets"]["positive_T_failed_pair"] = int(((ortho["T"] > 0)
                                                              & (ortho["worst"] <= 0)).sum())
        return report

    def parent(self, v, condition="all"):
        return v[self.slices[condition]].reshape(len(self.parents), -1).mean(1)

    def diff(self, after, before, name, field="fg", condition="all"):
        self.columns[name] = (self.parent(self.arms[after][field], condition)
                              - self.parent(self.arms[before][field], condition))
        if field == "signed_d":
            self.logits.add(name)
        return self.columns[name]

    def primary(self):
        conflict = self.diff("N", "W0", "W_conflict", condition="conflict")
        agree = self.diff("N", "W0", "W_agree", condition="agree")
        self.columns["H1_W"] = conflict - agree
        self.diff("Kswap", "Vswap", "H2_K", "fd")
        self.diff("G", "A", "H3_G", condition="agree")
        self.diff("Kswap", "N", "K_Baseline", "fd")
        self.diff("Vswap", "N", "V_Baseline", "fd")
        self.diff("Kswap", "Vswap", "K_minus_V_other", "control")
        self.diff("Vswap", "Kswap", "T_V_minus_K", "signed_d")
        for x, y in (("G", "A"), ("G", "N"), ("A", "N")):
            for cond in ("agree", "conflict", "all"):
                if (x, y, cond) != ("G", "A", "agree"):
                    self.diff(x, y, f"{x}{y}_{cond}", condition=cond)
        for k in ("Kswap", "Vswap"):
            self.diff(k, "N", k+"_recipient")
            self.diff(k, "N", k+"_other", "control")
        for v in VOCABS:
            ca, co = self.agree & self.slices[v], ~self.agree & self.slices[v]
            def contrast(x, y, mask, field="fg"):
                return (self.arms[x][field][mask].reshape(len(self.parents), -1).mean(1)
                        - self.arms[y][field][mask].reshape(len(self.parents), -1).mean(1))
            self.columns[v+"_H1"] = contrast("N", "W0", co)-contrast("N", "W0", ca)
            self.columns[v+"_H2"] = contrast("Kswap", "Vswap", ca|co, "fd")
            self.columns[v+"_H3"] = contrast("G", "A", ca)
        return {k: self.columns[k] for k in PRIMARY}

    def strong(self):
        for arm in STRONG:
            if arm not in self.arms:
                continue
            for baseline in ("N", "C4"):
                if arm == baseline or baseline not in self.arms:
                    continue
                # All four independent answers match the legacy C4 comparison.
                self.diff(arm, baseline, arm+"_minus_"+baseline, "good")
                for cond in ("agree", "conflict", "all"):
                    self.diff(arm, baseline, f"{arm}_minus_{baseline}_focus_{cond}", "fg", cond)
                self.diff(arm, baseline, arm+"_minus_"+baseline+"_first", "first")
                self.diff(arm, baseline, arm+"_minus_"+baseline+"_other", "control")

    def deep(self):
        """Full, unselected subset only. Masked descriptive flip counts are separate."""
        for arm in DEEP:
            if arm not in self.arms:
                continue
            for field in ("fg", "control", "fd", "signed_d"):
                self.diff(arm, "N", arm+"_minus_N_"+field, field)
            if arm.startswith("K") or arm in ("Qonly", "QK"):
                self.diff("Kswap", arm, "Kswap_minus_"+arm+"_donor", "fd")
                self.diff("Kswap", arm, "Kswap_minus_"+arm+"_other", "control")
        if "Unrel" in self.arms:
            for arm in ("N", "Unrel"):
                co, ag = [self.diff(arm, "W0", arm+"_minus_W0_"+cond, "fg", cond)
                          for cond in ("conflict", "agree")]
                self.columns["interaction_"+arm] = co-ag
            self.columns["interaction_N_minus_Unrel"] = (self.columns["interaction_N"]
                                                          - self.columns["interaction_Unrel"])
        for name, a, b, c, d in (("W_by_R", "N", "W0", "WR10", "WR00"),
                                  ("Q_by_K", "QK", "Qonly", "Konly", "N"),
                                  ("C4_inside_by_outside", "C4", "C4in", "C4out", "N"),
                                  ("Kswap_by_read", "KswapG", "KswapA", "G", "A"),
                                  ("W_by_read", "G", "A", "W0G", "W0A")):
            if not {a, b, c, d} <= self.arms.keys():
                continue
            for field in ("fg", "fd", "signed_d"):
                for cond in ("agree", "conflict", "all"):
                    x = self.diff(a, b, f"{a}_minus_{b}_{field}_{cond}", field, cond)
                    y = self.diff(c, d, f"{c}_minus_{d}_{field}_{cond}", field, cond)
                    key = f"{name}_{field}_{cond}"
                    self.columns[key] = x-y
                    if field == "signed_d":
                        self.logits.add(key)
        for a, b in (("Restore", "W0"), ("N", "Erase"), ("Kswap", "Vswap"),
                     ("Kswap", "N"), ("G", "Random"), ("G", "Shuffle")):
            if {a,b} <= self.arms.keys():
                for field in ("fg", "fd", "control", "signed_d"):
                    self.diff(a, b, f"{a}_minus_{b}_{field}", field)

    def compare(self, before, after, noise, archive):
        a, b = self.arms[before], self.arms[after]
        label = before+"_to_"+after
        actual_flip = (a["d"] * b["d"]) < 0
        to_donor = (a["signed_d"] > 0) & (b["signed_d"] < 0)
        forward = a["fg"] & b["fd"]
        backward = a["fd"] & b["fg"]
        def shift(mask):
            return dict(focus=paired(a["fg"][mask], b["fg"][mask]),
                        donor=paired(a["fd"][mask], b["fd"][mask]),
                        control=paired(a["control"][mask], b["control"][mask]),
                        status=transitions(take(a["status"], self.i)[mask],
                                           take(b["status"], self.i)[mask], len(STATUS)),
                        recipient_to_donor=int(forward[mask].sum()),
                        donor_to_recipient=int(backward[mask].sum()))
        out = {name: shift(mask) for name, mask in self.slices.items()}
        out["position"] = {k: paired(a["fg"][m], b["fg"][m]) for k, m in self.by_pos.items()}
        out["all_questions"] = paired(a["good"], b["good"])
        out["first"] = paired(a["first"], b["first"])
        out["flip"] = shift(actual_flip)
        out["recipient_direction_to_donor_direction"] = shift(to_donor)
        out["matching_states"] = transitions(a["mat"]["state"], b["mat"]["state"], 3)
        out["gamma_positive"] = paired(a["mat"]["gamma"] > 0, b["mat"]["gamma"] > 0)
        out["m_positive"] = paired(a["mat"]["m"] > 0, b["mat"]["m"] > 0)
        out["direction_positive"] = paired(a["signed_d"] > 0, b["signed_d"] > 0)
        out["physical_d_change"] = distribution(b["d"]-a["d"])
        out["signed_d_change"] = distribution(b["signed_d"]-a["signed_d"])
        out["pair_margin_change"] = distribution(b["pair"]-a["pair"])
        out["gamma_change"] = distribution(b["mat"]["gamma"]-a["mat"]["gamma"])
        out["standardized_gamma_change"] = distribution(b["std_gamma"]-a["std_gamma"])
        for kind, transform in (("energy", lambda z: z), ("standardized_energy", row_standardize)):
            summary, values = energy(transform(b["z"]), transform(a["z"]), noise)
            out[kind] = summary
            archive[label+"_"+kind] = values
        return out

    def checks(self):
        """Use mirror s -> -s within vocab and t, not sorted file adjacency."""
        out = {}
        for arm in ("WR00", "Kself", "A", "G", "W0A", "W0G", "KswapA", "KswapG"):
            if arm not in self.arms:
                continue
            x = self.arms[arm]
            if arm == "WR00":
                i = np.flatnonzero(self.s == 1)
                pairs = {k: (x[k][i], x[k][i ^ 2]) for k in ("z","top","text","stop","outside")}
            else:
                ref = self.arms[arm[:-1] if arm[:-1] in ("W0", "Kswap") else "N"]
                def region(v):
                    return v if arm == "Kself" else take(v, self.j)
                pairs = {k: (region(x[k]), region(ref[k])) for k in ("z","top","text","stop","outside")}
            out[arm] = dict(max_abs_candidate_delta=float(np.abs(pairs["z"][0]-pairs["z"][1]).max()),
                            **{k+"_differ": int((v != w).sum()) for k, (v,w) in pairs.items()})
        return out

    def archive(self):
        arrays = dict(ids=np.asarray(self.keys), parents=np.asarray(self.parents),
                      strata=np.asarray(self.strata), s=self.s, t=self.t, truth=self.y,
                      physical_columns=self.order, focus_questions=self.i)
        for arm, a in self.arms.items():
            for k in ("z", "top", "outside", "text", "stop", "status", "b", "d", "ell",
                      "pair", "o4", "ov", "min4", "minv", "std_gamma", "std_m"):
                arrays[arm+"_"+k] = a[k]
            arrays[arm+"_aligned"] = aligned(a["z"], self.y)
            arrays[arm+"_physical"] = aligned(a["z"], self.order)
            for k in ("gap", "m", "gamma", "state", "worst"):
                arrays[arm+"_"+k] = a["mat"][k]
        for key, v in self.columns.items():
            arrays["parent_"+key] = v
        return arrays

    def examples(self, comparisons):
        """Private route keys only, selecting first witnesses in deterministic panel order."""
        sample = {}
        for x,y in comparisons:
            a,b = self.arms[x],self.arms[y]
            patterns = dict(fixed=~a["fg"] & b["fg"], broken=a["fg"] & ~b["fg"],
                            donor=a["fg"] & b["fd"], reversed=a["fd"] & b["fg"],
                            pair_improved_but_broken=(a["pair"] < b["pair"])[:,None]
                                                      & a["fg"] & ~b["fg"])
            entries = {}
            for name, mask in patterns.items():
                valid = np.argwhere(mask)
                if valid.size:
                    k, col = valid[0]
                    entries[name] = dict(id=self.keys[k], question=int(self.i[k,col]),
                                         parent=self.parents[k//8], stratum=self.strata[k//8])
            sample[x+"_to_"+y] = entries
        return sample

    def secondary(self, deep, noise):
        pairs = [("N", arm) for arm in self.arms if arm != "N" and (not deep or arm in DEEP)]
        extra = ([("WR00", "WR10"), ("WR00", "W0"), ("WR10", "N"), ("W0", "Unrel"),
                  ("W0", "Restore"), ("Erase", "N"), ("W0A", "W0G"), ("KswapA", "KswapG"),
                  ("C4in", "C4"), ("C4out", "C4"), ("Qonly", "QK"), ("Konly", "QK"),
                  ("Random", "G"), ("Shuffle", "G"), ("A", "G"), ("Vswap", "Kswap"),
                  ("N", "Kswap"), ("W0", "N")] if deep else
                 [("W0", "N"), ("Vswap", "Kswap"), ("A", "G"), ("C4", "Row"),
                  ("C4", "Digit"), ("C4", "Wrong")])
        pairs += [(a,b) for a,b in extra if a in self.arms and b in self.arms]
        archive = self.archive()
        out = dict(n_parents=len(self.parents), arms={k:self.describe(a) for k,a in self.arms.items()},
                   comparisons={a+"_to_"+b:self.compare(a,b,noise,archive) for a,b in pairs},
                   checks=self.checks())
        if "C4" in self.arms:
            n, c = self.arms["N"]["good"], self.arms["C4"]["good"]
            out["repair_overlap"] = {}
            for arm in ("Row", "Digit", "Wrong", "C4in", "C4out"):
                if arm not in self.arms:
                    continue
                q = self.arms[arm]["good"]
                out["repair_overlap"][arm] = dict(
                    repaired=paired(c[~n], q[~n]), broken=paired(~c[n], ~q[n]))
        if deep:
            out["read_given_flip"] = {}
            for bg in ("W0", "Kswap"):
                if not {bg+"A", bg+"G"} <= self.arms.keys():
                    continue
                new = self.arms[bg]
                before, after = self.arms[bg+"A"], self.arms[bg+"G"]
                flip = (new["d"]*self.arms["N"]["d"]) < 0
                towards = (new["signed_d"] < 0) & (self.arms["N"]["signed_d"] > 0)
                out["read_given_flip"][bg] = {}
                for key, mask in (("unselected", self.slices["all"]), ("flip", flip),
                                  ("toward_donor", towards), ("no_flip", ~flip)):
                    dd = after["d"]-before["d"]
                    out["read_given_flip"][bg][key] = dict(
                        amplified=distribution((np.sign(new["d"])*dd)[mask]),
                        donor=paired(before["fd"][mask], after["fd"][mask]),
                        recipient=paired(before["fg"][mask], after["fg"][mask]))
        return out, archive, self.examples(pairs)


def bundle(path, arrays):
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            require(set(z.files) == set(arrays) and all(np.array_equal(z[k], v)
                    for k, v in arrays.items()), "different frozen statistics already exist")
        return
    with path.open("xb") as fp:
        np.savez_compressed(fp, **arrays)


def paired_models(panel, other, draws):
    require(other.keys == panel.keys and other.strata == panel.strata, "different cells or strata")
    left = panel.primary()
    right = other.primary()
    columns = {k:left[k]-right[k] for k in PRIMARY}
    for arm in CORE:
        for field in ("fg", "fd", "control"):
            columns[arm+"_"+field] = (panel.parent(panel.arms[arm][field])
                                       - other.parent(other.arms[arm][field]))
    return infer(columns, panel.strata, draws=draws)


def run(root, split, directory, *, output=None, paired_run=None, noise=0., draws=DRAWS):
    require(np.isfinite(noise) and noise >= 0, "invalid replay noise")
    items, truth = read_input(root, split)
    keys, parents, strata, selected = layout(items, truth)
    deep_keys = [keys[8*p+i] for p in selected for i in range(8)]
    path = directory / "observations.jsonl"
    obs_sha = digest(path)
    group, rows, skipped = read_observations(path, items, set(deep_keys), split)
    full = Panel(keys, parents, strata, items, truth, rows, CORE+STRONG)
    full.primary()
    full.strong()
    equivalence = {"H3_G", "Row_minus_C4"} & full.columns.keys()
    estimates = infer(full.columns, strata, draws=draws, equivalence=equivalence,
                      units_logit=full.logits)
    planned = CORE if split == "xfer" else CORE+STRONG+DEEP
    primary = dict(group=group, split=split, n_parents=len(parents), draws=draws, seed=SEED,
                   estimates=estimates, observed_arms=[a for a in planned if a in rows],
                   not_observed=[a for a in planned if a not in rows],
                   other_records_ignored=skipped,
                   counts={arm:{cond:full.raw(v, full.slices[cond]) for cond in
                           ("all", "agree", "conflict")} for arm,v in full.arms.items()},
                   scope=("H1_W, H2_K, H3_G confirmatory only for the frozen Qwen text DEV run. "
                          "All other estimates and runs descriptive."),
                   rules=dict(family=PRIMARY, bootstrap="paired parents, ordinary and stratified",
                      ci="Bonferroni 98.3333% family, otherwise 95%; ci95 always ordinary coverage",
                      sparse="fewer than ten nonzero parents; sign_p tests direction excluding ties",
                      equivalence="nondegenerate paired 90% strictly within +/-0.02. "
                                  "H3 uses aligned focus. Row minus C4 uses all questions.",
                      degenerate="No directional or equivalence support from a collapsed interval.",
                      thresholds="1/2/3/5 pp engineering sensitivity. MDE80 = 3.24 * parent SE.",
                      counts="fg=focus correct, fd=focus donor, control=nonfocus correct, "
                             "good=all correct responses, stop=all stopped responses, "
                             "fg_first/fg_strict=focus vocabulary first/strict four. "
                             "Focus and control each have focus_n questions. All have 2*focus_n."))
    secondary = dict(group=group, split=split, definitions=dict(
        near_abs=NEAR, quantiles=[0, .05, .25, .50, .75, .95, 1],
        status_order=STATUS, matching_states=["m>0", "m<=0<gamma", "gamma<=0"],
        transitions="before rows to after columns. Flip means strict physical d sign reversal.",
        margin="pair=yd-|b|, o4/ov=strongest non-pair competition, min4/minv=min(pair,o)",
        format="first uses exact decoded token. Complete answer requires stop and stripped exact digit.",
        standardized="row-centered, divided by population SD; constant rows become zero.",
        energy="squared row- and double-centered norms. Ratio only above input noise.",
        replay_noise_energy=noise, positions="zero-based physical row pair_control_swap",
        overlap="C4 before, comparator after, conditioned on N errors or N successes",
        grouping="Tables and questions are descriptive. Only parent blocks enter the bootstrap."))
    secondary["full"], archive, examples = full.secondary(False, noise)
    deep_archive = deep_examples = None
    if set(DEEP) & rows.keys():
        require(len(selected) == 48, "wrong deep sample size")
        deep = Panel(deep_keys, [parents[i] for i in selected], [strata[i] for i in selected],
                     items, truth, rows, CORE+STRONG+DEEP)
        deep.deep()
        secondary["deep"], deep_archive, deep_examples = deep.secondary(True, noise)
        secondary["deep"]["estimates"] = infer(deep.columns, deep.strata, draws=draws, family=(),
                                                units_logit=deep.logits)
    if paired_run is not None:
        other_path = paired_run / "observations.jsonl"
        other_sha = digest(other_path)
        other_group, other_rows, _ = read_observations(other_path, items, set(deep_keys), split)
        other = Panel(keys, parents, strata, items, truth, other_rows, CORE)
        secondary["paired"] = dict(other_group=other_group, direction="this minus other",
                                   estimates=paired_models(full, other, draws))
        require(digest(other_path) == other_sha, "paired observations changed during scoring")
    require(digest(path) == obs_sha, "observations changed during scoring")
    target = output if output is not None else directory
    private = target / "private_statistics"
    private.mkdir(parents=True, exist_ok=True)
    dump(private / "index.json", dict(observations_sha256=obs_sha,
        other_sha256=other_sha if paired_run is not None else None,
        cycle_indices=CYCLES, axis="question order; digits 5..8 as 0..3, -1 invalid",
        energy_columns=["row_squared","double_squared","valid_ratio"],
        examples_full=examples, examples_deep=deep_examples))
    bundle(private / "tables.npz", archive)
    if deep_archive is not None:
        bundle(private / "deep.npz", deep_archive)
    dump(target / "secondary.json", secondary)
    dump(target / "primary.json", primary)
    return primary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("dev", "xfer"))
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paired", type=Path, help="another run on the SAME input panel")
    parser.add_argument("--noise", type=float, default=0.,
                        help="maximum row-centered squared replay energy; zero for exact replay")
    args = parser.parse_args()
    result = run(args.root, args.split, args.run_dir, output=args.output,
                 paired_run=args.paired, noise=args.noise)
    print(json.dumps({k:result["estimates"][k] for k in PRIMARY}, allow_nan=False))
