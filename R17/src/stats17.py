"""Offline R17 analysis. Resample whole independent parent or database clusters.

Canonical order inside a parent is (read permutation, write permutation,
active row). Candidate columns 0..2 belong to queried entities, 3..5 to the
three competing entities. Invalid and unfinished generations never count as a
candidate, and remain in every unconditional denominator.
"""
import argparse
import json
import os
import unicodedata
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np


def require(ok, why):
    if not ok:
        raise ValueError(why)


PERMS = np.array(list(permutations(range(3))))
PAIRS = list(combinations(range(3), 2))
RR = np.broadcast_to(PERMS[:, None, :], (6, 6, 3))
WW = np.broadcast_to(3 + PERMS[None, :, :], (6, 6, 3))
ROW = np.broadcast_to(np.arange(3), (6, 6, 3))
DRAWS, SEED = 50000, 170113
GEO = ("induce", "induce_fixed", "induce_ctrl", "induce_wrong",
       "block", "block_fixed", "block_ctrl", "block_wrong")


def alignment(m):
    """Diagonal mean minus off-diagonal mean, over the last two axes only."""
    m = np.asarray(m, dtype=np.float64)
    n = m.shape[-1]
    require(n > 1 and m.shape[-2] == n, "need square alignment matrices")
    return (np.trace(m, axis1=-2, axis2=-1) - m.sum(axis=(-1, -2))/n)/(n-1)


def alignments(x):
    """Return full and two-row contrasts per parent, read and competing value.

    x[r,w,i,a] is the response for competing value a. Average the two writers
    with fixed j before taking A. Removing one row removes its column as well.
    """
    x = np.asarray(x, dtype=np.float64)
    require(x.shape == (6, 6, 3, 3), "incomplete 6 x 6 x 3 x 3 cross")
    m = np.einsum("rwia,wja->raij", x, PERMS[:, :, None] == np.arange(3))/2
    pair = np.stack([(m[..., i, i]+m[..., j, j]-m[..., i, j]-m[..., j, i])/2
                     for i, j in PAIRS], axis=-1)
    full = alignment(m)
    require(np.allclose(full, pair.mean(-1), atol=1e-10, rtol=1e-10),
            "pair contrasts disagree with A")
    return full, pair


def swap_pairs(i, j):
    """Unordered pairs of permutations differing only by transposing i and j."""
    return [(p, q) for p, q in combinations(range(6), 2)
            if PERMS[p, 3-i-j] == PERMS[q, 3-i-j]]


def indices():
    # Two writers predicting distinct errors on one question, 6*3*12 pairs.
    donors = [[(r, u, i), (r, v, i)]
              for r in range(6) for i in range(3) for u, v in combinations(range(6), 2)
              if PERMS[u, i] != PERMS[v, i]]
    # 27 2x2x2 cubes. The two entities and two competing values swap in place.
    # Adjacent cells are for the same read, same entity and opposite writers.
    cubes = [[(r, w, i if PERMS[r, i] == e else j)
              for r in reads for e in PERMS[reads[0], [i, j]] for w in writes]
             for i, j in PAIRS for reads in swap_pairs(i, j)
             for writes in swap_pairs(i, j)]
    require(len(cubes) == 27 and len(donors) == 216, "invalid permutation design")
    return tuple(np.asarray(donors).transpose(2, 0, 1)), tuple(np.asarray(cubes).transpose(2, 0, 1))


DONOR, CUBE = indices()


def normalize(x, natural):
    return unicodedata.normalize("NFKC", x).strip().casefold() if natural else x.strip()


def read_inputs(truth_file, obs_file):
    truth, obs, modalities, tags = {}, defaultdict(dict), set(), defaultdict(set)
    with Path(truth_file).open(encoding="utf-8-sig") as f:
        for line in f:
            t = json.loads(line)
            p = t["pid"]
            require(isinstance(p, str) and p and p not in truth, "invalid/duplicate pid")
            require(isinstance(t["cluster"], str) and t["cluster"], "missing cluster")
            require(len(t["values"]) == 6 and all(type(v) is str for v in t["values"]),
                    "need six strings")
            require(type(t["focus"]) is int and 3 <= t["focus"] <= 5, "invalid focus")
            if "offset" in t:
                require(type(t["offset"]) is int and abs(t["offset"]) == 1 and
                        t["rows"][-1] - t["rows"][0] == 2,
                        "offset signal must be +1 or -1 with contiguous active rows")
            require(all(type(k) is int for k in t["second"] + t["rows"]) and
                    sorted(t["second"]) == list(range(6)) and len(t["rows"]) == 3 and
                    t["rows"] == sorted(set(t["rows"])) and set(t["rows"]) <= set(range(6)),
                    "invalid physical layout")
            truth[p] = t
    with Path(obs_file).open(encoding="utf-8-sig") as f:
        for line in f:
            o = json.loads(line)
            p, arm, r, w = (o[k] for k in ("pid", "arm", "r", "w"))
            require(p in truth and type(arm) is str and arm and "." not in arm,
                    "unknown parent or malformed arm")
            require(all(type(i) is int and 0 <= i < 6 for i in (r, w)), "invalid cell")
            require((arm, r, w) not in obs[p], "duplicate observation")
            require(o.get("status", "ok") == "ok", "technical failure")
            for k in ("model", "template", "modality", "run_id"):
                if k in o:
                    tags[k].add(o[k])
            ans, stop, scores = o["answers"], o["stopped"], o["scores"]
            require(isinstance(ans, list) and len(ans) == 3 and all(type(x) is str for x in ans)
                    and isinstance(stop, list) and len(stop) == 3 and all(type(x) is bool for x in stop),
                    "malformed answers or stopping flags")
            modalities.add(scores is None)
            if scores is not None:
                s = np.asarray(scores)
                require(s.shape == (3, 6) and s.dtype.kind in "iuf" and np.isfinite(s).all(),
                        "invalid candidate scores")
            obs[p][arm, r, w] = ans, stop, scores
    require(len(modalities) == 1 and truth and set(obs) == set(truth), "mixed or incomplete panel")
    require(len({"offset" in t for t in truth.values()}) == 1, "mixed offset panels")
    require(all(len(v) == 1 for v in tags.values()), "mixed observation groups")
    arms = sorted({arm for rows in obs.values() for arm, _, _ in rows})
    require("00" in arms and all(len(x) == len(arms)*36 for x in obs.values()),
            "missing native or unpaired arm/parent grid")
    return truth, obs, arms, modalities.pop()


def canonical(t, obs, arms, natural):
    values = [normalize(x, natural) for x in t["values"]]
    require(len(set(values)) == 6 and all(values), "empty/colliding normalized candidates")
    if not natural:
        require(all(len(x) == 1 for x in values), "expected single-character candidates")
    ids = {v: i for i, v in enumerate(values)}
    answers, logits = {}, {}
    for arm in arms:
        y = answers[arm] = np.empty((6, 6, 3), dtype=np.int8)
        if not natural:
            z = logits[arm] = np.empty((6, 6, 3, 6), dtype=np.float64)
        for r, perm in enumerate(PERMS):
            for w in range(6):
                a, stop, s = obs[arm, r, w]
                if arm in ("00", "Wnative"):
                    ref = (arm, r, 0) if arm == "00" else (arm, 0, w)
                    require(obs[ref] == (a, stop, s), "native reuse inconsistent: " + arm)
                y[r, w] = [ids.get(normalize(a[e], natural), -1) if stop[e] else -2 for e in perm]
                if not natural:
                    z[r, w] = np.asarray(s)[perm]
    return answers, logits


def at(z, idx):
    return np.take_along_axis(z, idx[..., None], axis=-1)[..., 0]


class Parent:
    """Produce one scalar (or numerator/denominator pair) per registered measure."""
    def __init__(self, t, obs, arms, natural):
        self.y, self.z = canonical(t, obs, arms, natural)
        self.focus = t["focus"]
        self.offset = t.get("offset")
        self.physical = np.asarray(t["second"])[np.asarray(t["rows"])]
        self.correct = {a: y == RR for a, y in self.y.items()}
        self.pred = {a: y == WW for a, y in self.y.items()}
        self.native = self.correct["00"]
        self.ww = self.correct.get("Wnative")
        self.both = None if self.ww is None else self.native & self.ww
        self.values, self.counts, self.ratios = {}, {}, set()
        for arm in arms:
            self.arm(arm)
        for arm in ("self", "exact"):
            if arm in arms:
                self.rate(arm+".raw_different", [
                    (obs[arm, r, w][0][e], obs[arm, r, w][1][e]) !=
                    (obs["00", r, w][0][e], obs["00", r, w][1][e])
                    for r, w, e in np.ndindex((6, 6, 3))])
                if self.z:
                    self.val(arm+".max_logit_abs", np.abs(self.z[arm]-self.z["00"]).max())
        if "11" in arms:
            if all("fix"+str(i) in arms for i in range(3)):
                self.fix()
            self.switches()
        if "full" in arms:
            for a in ("full_repair", "full_ctrl"):
                if a in arms:
                    self.recovery(a, "full", self.y[a])
        self.contrasts(arms)

    def val(self, key, x):
        require(key not in self.values, "duplicate metric " + key)
        self.values[key] = float(np.mean(x))

    def rate(self, key, hits, eligible=None):
        hits = np.asarray(hits, dtype=bool)
        if eligible is None:
            num, den = int(hits.sum()), hits.size
        else:
            require(hits.shape == eligible.shape, "conditional masks do not match")
            num, den = int((hits & eligible).sum()), int(eligible.sum())
            self.ratios.add(key)
        self.counts[key] = num, den
        self.val(key, num/den if den else 0.)

    def arm(self, a):
        k = a+"."
        y, c, p = self.y[a], self.correct[a], self.pred[a]
        other = (y >= 3) & ~p
        h = y[..., None] == np.arange(3, 6)
        whole, pairs = alignments(h)
        contrast = p.astype(float) - .5*other
        require(abs(contrast.mean()-whole.mean()) < 1e-12, "inconsistent A")
        self.val(k+"A", contrast)
        self.val(k+"A_focus", whole[:, self.focus-3])
        for j, (i, l) in enumerate(PAIRS):
            self.val(k+"A_pair_"+str(i)+str(l), pairs[..., j])
        self.val(k+"A_min_pair", pairs.mean(axis=(0, 1)).min())
        for j in range(3):
            self.val(k+"A_wrong_"+str(j+3), whole[:, j])
        # Fixed cyclic false matches are algebraically dependent on true A.
        for shift in (1, 2):
            false = y == np.roll(WW, -shift, axis=-1)
            self.val(k+"A_shift_"+str(shift), 1.5*false-.5*(y >= 3))
        flags = dict(acc=c, pred=p, other_donor=other, other_queried=(y >= 0) & (y < 3) & ~c,
                     invalid=y == -1, unstopped=y == -2, same_physical=y == self.physical,
                     native_to_pred=self.native & p, native_to_other=self.native & ~c & ~p,
                     native_to_wrong=self.native & ~c, native_gain=~self.native & c)
        for name, flag in flags.items():
            self.rate(k+name, flag)
        on = WW == self.focus
        self.rate(k+"focus_on", (y == self.focus)[on])
        self.rate(k+"focus_off", (y == self.focus)[~on])
        self.rate(k+"focus_native_to_pred", (self.native & p)[on])
        # Wrong-query control takes row i+1's signal at row i. Measure the new
        # predicted recipient separately from the whole three-value contrast.
        shifted = np.roll(WW, -1, axis=-1) == self.focus
        self.rate(k+"focus_shift_on", (y == self.focus)[shifted])
        self.rate(k+"focus_shift_off", (y == self.focus)[~shifted])
        self.rate(k+"focus_shift_native", (self.native & (y == self.focus))[shifted])
        self.val(k+"A_focus_shift", self.values[k+"focus_shift_on"] -
                 self.values[k+"focus_shift_off"])
        if self.offset is not None:
            self.slot_metrics(a)
        require(abs(self.values[k+"focus_on"]-self.values[k+"focus_off"] -
                    self.values[k+"A_focus"]) < 1e-12, "focus mismatch")
        if self.both is not None:
            self.rate(k+"src_both", self.both)
            self.rate(k+"p_break", self.both & p)
            self.rate(k+"p_break_cond", p, self.both)
            self.rate(k+"p_break_other", self.both & other)
            self.val(k+"p_break_alt", .5*(self.both & other))
            self.val(k+"p_break_net", self.both * contrast)
            self.val(k+"p_break_alt4", .25*(self.both & (y >= 0) & ~p & ~c))
            self.rate(k+"focus_p_break", (self.both & p)[on])
            self.rate(k+"focus_p_break_cond", p[on], self.both[on])
            self.val(k+"focus_p_break_net", (self.both & p)[on].mean() -
                     (self.both & (y == self.focus))[~on].mean())
        if self.z:
            z = self.z[a]
            d = z[..., 3:] - at(z, RR)[..., None]
            score, by_pair = alignments(d)
            self.val(k+"A_logit", score)
            self.val(k+"A_logit_focus", score[:, self.focus-3])
            self.val(k+"focus_logit_on", d[..., self.focus-3][on])
            self.val(k+"focus_logit_off", d[..., self.focus-3][~on])
            self.val(k+"A_logit_focus_shift", d[..., self.focus-3][shifted].mean() -
                     d[..., self.focus-3][~shifted].mean())
            for j, (i, l) in enumerate(PAIRS):
                self.val(k+"A_logit_pair_"+str(i)+str(l), by_pair[..., j])
            self.rate(k+"top_tie", (z == z.max(-1, keepdims=True)).sum(-1) > 1)
        if a == "00":
            require(self.values[k+"A"] == self.values[k+"A_focus"] == 0.,
                    "reused native answers must have zero alignment")

    def slot_metrics(self, a):
        """When the reader has a leading filler, its row i and writer row i+1
        occupy the same token slot. Never wrap to a fictitious boundary slot.
        """
        k, y = a+".", self.y[a]
        j = ROW+self.offset
        eligible = (j >= 0) & (j < 3)
        ii = WW[eligible]
        jj = np.take_along_axis(WW, j.clip(0, 2), axis=-1)[eligible]
        require(eligible.sum() == 72 and (ii != jj).all(), "invalid slot conflict")
        row, slot = y[eligible] == ii, y[eligible] == jj
        self.rate(k+"offset_coverage", eligible)
        self.rate(k+"offset_row", row)
        self.rate(k+"offset_slot", slot)
        self.rate(k+"offset_neither", ~row & ~slot)
        self.rate(k+"offset_boundary_row", self.pred[a][~eligible])
        self.val(k+"offset_delta", row.astype(float)-slot)
        if self.z:
            z = self.z[a][eligible]
            self.val(k+"offset_logit", at(z, ii)-at(z, jj))

    def recovery(self, label, base, after):
        k = label+"."
        before = self.y[base]
        c0, c1, p0, p1 = before == RR, after == RR, before == WW, after == WW
        self.val(k+"delta_acc", c1.astype(float)-c0)
        self.val(k+"pred_drop", p0.astype(float)-p1)
        self.rate(k+"recover", ~c0 & c1)
        self.rate(k+"damage", c0 & ~c1)
        self.rate(k+"pred_to_truth", p0 & c1)
        self.rate(k+"path", self.native & p0 & c1)
        if self.both is not None:
            self.rate(k+"path_both", self.both & p0 & c1)

    def fix(self):
        """Each fix targets an entity, not its physical row. Retain both bystanders."""
        edited = np.stack([self.y["fix"+str(i)] for i in range(3)], axis=-1)
        target = np.arange(3) == RR[..., None]
        matched = self.restored = at(edited, RR)
        self.recovery("fix", "11", matched)
        c0 = np.broadcast_to(self.correct["11"][..., None], edited.shape)
        c1 = edited == RR[..., None]
        p0 = np.broadcast_to(self.pred["11"][..., None], edited.shape)
        d = c1.astype(float)-c0
        dp = p0.astype(float)-(edited == WW[..., None])
        self.val("fix.off_delta", d[~target])
        self.val("fix.selective", d[target].mean()-d[~target].mean())
        self.val("fix.pred_selective", dp[target].mean()-dp[~target].mean())
        self.rate("fix.off_damage", (c0 & ~c1)[~target])
        self.rate("fix.off_gain", (~c0 & c1)[~target])
        for e in range(3):
            self.val("fix.selective_"+str(e), d[..., e][RR == e].mean() -
                     d[..., e][RR != e].mean())
        if "fixctrl" in self.y:
            self.recovery("fixctrl", "11", self.y["fixctrl"])

    def switches(self):
        """All 216 eligible writer pairs and the 27 swaps, never separate samples."""
        y = self.y["11"]
        pred, ans = WW[DONOR], y[DONOR]
        fwd = (ans == pred).all(-1)
        rev = (ans == pred[:, ::-1]).all(-1)
        rr = self.native[DONOR].all(-1)
        self.rate("11.donor_F", fwd)
        self.rate("11.donor_R", rev)
        self.val("11.donor_net", fwd.astype(float)-rev)
        self.rate("11.donor_native_F", rr & fwd)
        if hasattr(self, "restored"):
            back = (self.restored[DONOR] == RR[DONOR]).all(-1)
            self.rate("11.donor_path", rr & fwd & back)
        if self.both is not None:
            src = self.both[DONOR].all(-1)
            self.rate("11.donor_sources", src)
            self.rate("11.donor_src_F", src & fwd)
            self.rate("11.donor_src_R", src & rev)
            self.val("11.donor_src_net", src * (fwd.astype(float)-rev))
            self.rate("11.donor_src_F_cond", fwd, src)
            self.rate("11.donor_src_R_cond", rev, src)
            if hasattr(self, "restored"):
                self.rate("11.donor_path_both", src & fwd & back)
        if self.z:
            z = self.z["11"][DONOR]
            d = at(z, pred)-at(z, pred[:, ::-1])
            self.rate("11.donor_F_strict", fwd & (d > 0).all(-1))
            self.rate("11.donor_score_tied", (d == 0).any(-1))
        y8, w8 = y[CUBE].reshape(27, 4, 2), WW[CUBE].reshape(27, 4, 2)
        f = (y8 == w8).all(-1)
        r = (y8 == w8[..., ::-1]).all(-1)
        j = (f.astype(float)-r).mean(-1)
        exact = f.all(-1)
        self.rate("11.cube_F", f)
        self.rate("11.cube_R", r)
        self.val("11.J", j)
        self.rate("11.cube_J_pos", j > 0)
        self.rate("11.cube_all", exact)
        self.rate("11.cube_reverse_all", r.all(-1))
        if self.z:
            # Signed margin is z(predicted error)-z(the opposite writer's error).
            z = self.z["11"][CUBE].reshape(27, 4, 2, 6)
            margin = at(z, w8)-at(z, w8[..., ::-1])
            C, L = margin.mean((1, 2)), margin.min((1, 2))
            self.val("11.C", C)
            self.val("11.L", L)
            self.rate("11.cube_C_pos", C > 0)
            self.rate("11.cube_L_pos", L > 0)
            self.rate("11.cube_has_tie", (margin == 0).any((1, 2)))
            self.rate("11.cube_J_C_pos", (j > 0) & (C > 0))
            self.rate("11.cube_J_no_C", (j > 0) & (C <= 0))
            self.rate("11.cube_joint", exact & (L > 0) & (C > 0) & (j > 0))
            self.val("11.parent_J_C_pos", (j.mean() > 0) and (C.mean() > 0))
            self.val("11.parent_any_joint", (exact & (L > 0)).any())

    def contrasts(self, arms):
        # Form differences before resampling. Unavailable arms produce no contrast.
        pairs = {("11", b) for b in arms if b != "11"}
        pairs.update((a, "00") for a in arms if a != "00")
        pairs.update(("10", b) for b in arms if b not in ("10", "11"))
        pairs.update((a, "10") for a in GEO if a in arms)
        pairs.update([("induce", "induce_ctrl"), ("induce", "induce_wrong"),
                      ("block_ctrl", "block"), ("block_wrong", "block"),
                      ("induce_fixed", "induce"), ("block_fixed", "block")])
        pairs.update([("full", "full_repair"), ("full", "full_ctrl"),
                      ("full_repair", "full_ctrl"), ("block", "control_head")])
        for a, b in sorted(pairs):
            if a not in arms or b not in arms:
                continue
            k = a+"-"+b+"."
            for name in ("A", "A_focus", "A_logit", "A_logit_focus", "acc", "pred",
                         "native_to_pred", "native_to_wrong", "p_break", "p_break_net",
                         "focus_logit_on", "focus_logit_off", "focus_on", "focus_off",
                         "focus_native_to_pred", "offset_delta", "offset_logit",
                         "A_focus_shift", "A_logit_focus_shift", "focus_shift_native"):
                if a+"."+name in self.values:
                    self.val(k+name, self.values[a+"."+name]-self.values[b+"."+name])
            if a in GEO or b in GEO or (a, b) in (("10", "00"), ("11", "01")):
                # For a-b, gains occur when moving from b to a. Compare complete
                # generated answers on the 36 aligned cells and 72 other cells.
                on = WW == self.focus
                fa, fb = self.y[a] == self.focus, self.y[b] == self.focus
                self.rate(k+"focus_gain", (fa & ~fb)[on])
                self.rate(k+"focus_loss", (~fa & fb)[on])
                self.rate(k+"truth_to_focus", (fa & self.correct[b])[on])
                self.rate(k+"focus_to_truth", (fb & self.correct[a])[on])
                self.rate(k+"focus_gain_off", (fa & ~fb)[~on])
                self.rate(k+"focus_loss_off", (~fa & fb)[~on])
                self.rate(k+"focus_path", (self.native & fa & self.correct[b])[on])
                self.rate(k+"focus_off_damage", (self.correct[b] & ~self.correct[a])[~on])
            if (a, b) in (("11", "00"), ("10", "00"), ("11", "01"), ("full", "00")):
                self.rate(k+"pred_gain", self.pred[a] & ~self.pred[b])
                self.rate(k+"pred_loss", ~self.pred[a] & self.pred[b])
                self.rate(k+"acc_gain", self.correct[a] & ~self.correct[b])
                self.rate(k+"acc_loss", ~self.correct[a] & self.correct[b])
        if {"00", "10", "01", "11"} <= set(arms):
            for name in ("A", "A_focus", "A_logit_focus", "acc", "pred"):
                if "11."+name in self.values:
                    self.val("interaction."+name,
                             self.values["11-01."+name]-self.values["10-00."+name])
        if {"11", "01"} <= set(arms):
            on = WW == self.focus
            recovered = self.native & self.pred["11"] & self.correct["01"]
            self.rate("omit_focus.path_on", recovered[on])
            self.rate("omit_focus.path_off", recovered[~on])
            self.val("omit_focus.selective", recovered[on].mean()-recovered[~on].mean())
        for a, b in (("fix", "fixctrl"), ("full_repair", "full_ctrl")):
            for name in ("delta_acc", "pred_drop", "recover", "damage", "path", "path_both"):
                if a+"."+name in self.values and b+"."+name in self.values:
                    self.val(a+"-"+b+"."+name, self.values[a+"."+name]-self.values[b+"."+name])


def draws_matrix(n, draws, seed):
    rng = np.random.default_rng(seed)
    weights = np.empty((draws, n), dtype=np.float64)
    for start in range(0, draws, 500):
        k = min(500, draws-start)
        idx = rng.integers(n, size=(k, n)) + np.arange(k)[:, None]*n
        weights[start:start+k] = np.bincount(idx.ravel(), minlength=k*n).reshape(k, n)
    return weights/n


def infer(parents, clusters, *, draws=DRAWS, seed=SEED):
    """Equal cluster weights. Conditional rates divide weighted event counts by
    weighted eligible counts *inside* each draw. No empty support is imputed.
    """
    names = sorted(parents[0].values)
    ratios = sorted(parents[0].ratios)
    require(all(sorted(p.values) == names and sorted(p.ratios) == ratios and
                p.counts.keys() == parents[0].counts.keys() for p in parents),
            "unpaired metric columns")
    n, g = len(parents), max(clusters)+1
    weights = np.zeros((g, n))
    weights[clusters, np.arange(n)] = 1
    weights /= weights.sum(1, keepdims=True)
    x = np.array([[p.values[k] for k in names] for p in parents])
    require(np.isfinite(x).all(), "nonfinite parent metrics")
    by_cluster = weights @ x
    res, pending, raw, denominator = {}, {}, {}, {}
    for j, key in enumerate(names):
        group = by_cluster[:, j]
        info = res[key] = {}
        raw[key] = x[:, j].tolist()
        counts = None
        if key in parents[0].counts:
            counts = np.array([p.counts[key] for p in parents])
            info["num"], info["den"] = (int(v) for v in counts.sum(0))
        if key in ratios:
            num, den = (weights @ counts).T
            point = float(num.sum()/den.sum()) if den.sum() else None
            group = np.divide(num, den, out=np.zeros(g), where=den > 0)[den > 0]
            raw[key] = [v if d else None for v, d in zip(raw[key], counts[:, 1])]
            denominator[key] = counts[:, 1].tolist()
        else:
            num, den = group, np.ones(g, dtype=float)
            point = float(group.mean())
            info["sd"] = float(group.std(ddof=1)) if g > 1 else None
        info.update(mean=point, positive=int((group > 0).sum()), zero=int((group == 0).sum()),
                    negative=int((group < 0).sum()), support=len(group))
        if point is None:
            info.update(ci95=None, degenerate=True, direction="uncertain", valid_draws=0)
        elif np.ptp(group) == 0 and len(group) == g:
            info.update(ci95=[point, point], degenerate=True, direction="uncertain",
                        valid_draws=draws)
        else:
            h = (num.tobytes(), den.tobytes() if key in ratios else None)
            if h not in pending:
                pending[h] = (num, den if key in ratios else None, [])
            pending[h][2].append(key)
    if pending:
        boot = draws_matrix(g, draws, seed)
        tasks = list(pending.values())
        for start in range(0, len(tasks), 32):
            batch = tasks[start:start+32]
            sample = boot @ np.column_stack([t[0] for t in batch])
            regular = [i for i, (_, den, _) in enumerate(batch) if den is None]
            bounds = {}
            if regular:
                q = np.quantile(sample[:, regular], [.025, .975], axis=0, overwrite_input=True)
                bounds.update(zip(regular, q.T.tolist()))
            for j, (_, den, group_keys) in enumerate(batch):
                if den is None:
                    lohi, valid = bounds[j], draws
                else:
                    d = boot @ den
                    ok = d > 0
                    valid = int(ok.sum())
                    lohi = (np.quantile(sample[ok, j]/d[ok], [.025, .975]).tolist()
                            if valid else None)
                deg = (valid != draws or lohi is None or lohi[1]-lohi[0] <= 1e-14)
                direction = ("uncertain" if deg else "positive" if lohi[0] > 0 else
                             "negative" if lohi[1] < 0 else "uncertain")
                for key in group_keys:
                    res[key].update(ci95=lohi, degenerate=deg, direction=direction,
                                    valid_draws=valid)
    return res, dict(clusters=clusters, metrics=raw, conditional_denominators=denominator)


def evaluate(truth_file, obs_file, *, draws=DRAWS, seed=SEED):
    truth, obs, arms, natural = read_inputs(truth_file, obs_file)
    ids = sorted(truth)
    labels = sorted({t["cluster"] for t in truth.values()})
    index = {v: i for i, v in enumerate(labels)}
    clusters = [index[truth[p]["cluster"]] for p in ids]
    parents = [Parent(truth[p], obs.pop(p), arms, natural) for p in ids]
    metrics, contrasts = infer(parents, clusters, draws=draws, seed=seed)
    summary = dict(
        n_parents=len(parents), n_clusters=len(labels), n_conditions=108*len(parents),
        arms=arms, scores=not natural, offset="offset" in truth[ids[0]],
        endpoint="11.A" if "11" in arms else None,
        analysis="Qwen DEV 11.A is primary only in the prespecified panel. All other estimates descriptive.",
        bootstrap=dict(draws=draws, seed=seed, method="paired equal-cluster percentile 95%",
                       conditional="ratio of cluster-weighted counts, undefined draws excluded and flagged",
                       degenerate="constant or collapsed estimates provide no directional inference"),
        convention=dict(
            units="fractions except score, logit and margin quantities",
            counts="raw pooled counts over the design, including native rows reused across cells",
            score="10 single-value effect uses A_focus. A averages three candidate-specific A values.",
            focus="36 on-target and 72 off-target cells per parent. Gain in a-b denotes a new hit under a.",
            focus_path="In a-b, native correct, a gives the aligned focus, b correct, out of all 36.",
            focus_shift="A_focus_shift maps each read row i to writer row (i+1) mod 3.",
            offset="Row minus slot only over 72 conflicts. The 36 boundary rows have no in-group slot.",
            false_match="shift_1 and shift_2 are cyclic reassignments and dependent contrasts",
            pair="A_pair_ij retains only rows i,j and matching columns, indexed within active rows",
            eight="27 overlapping read/write transposition cubes per parent. J is mean forward minus reverse.",
            donor="216 distinct-prediction writer pairs per parent. F and R are forward and reverse.",
            break_alt="half the rate to either other writer-side candidate, both sources correct",
            status="unfinished and invalid answers stay in unconditional denominators"),
        metrics=metrics)
    return summary, contrasts


def write_once(path, obj):
    data = (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n").encode()
    if path.exists() and path.read_bytes() == data:
        return
    with path.open("xb") as f:
        f.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary, contrasts = evaluate(args.truth, args.observations)
    args.output.mkdir(exist_ok=True, parents=True)
    write_once(args.output/"contrasts.json", contrasts)
    write_once(args.output/"summary.json", summary)
    print(json.dumps(dict(parents=summary["n_parents"], clusters=summary["n_clusters"],
                          A=summary["metrics"].get("11.A")), ensure_ascii=False))


if __name__ == "__main__":
    main()
