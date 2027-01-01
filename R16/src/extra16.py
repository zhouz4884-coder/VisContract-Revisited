"""R16 post-freeze variant scorer. No render, model or prediction imports.

python -B src/extra16.py INPUT_DIR {dev,xfer} RUN_DIR [--baseline]

Reads variants.jsonl. --baseline additionally pairs matching observation arms
from observations.jsonl in RUN_DIR, e.g. for planned text-to-vision comparisons.
No per-question text or table identifiers are emitted.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from score16 import CORE, STRONG, digest, dump, layout, paired, read_input, require, take
from _stat_core import CYCLES, DRAWS, IDX, SEED, distribution, infer, match
import numpy as np


BOX = {"number":"1234", "letter":"KMRT"}
PERSON = ("askp", "image_askp", "blank_askp")
HIDDEN = ("blank", "blank_askp", "unrelated")
VARIANTS = ("text", "reword", "askv", "explicit", "unrelated", "nondonor", "repeat",
            "newdigits", "indent", "pad", "bridge", "image", "blank", "full") + PERSON
DEEP = ("repeat", "newdigits", "bridge", "indent", "pad","explicit")
BRIDGE_ARMS = ("N", "one", "two", "cut", "reopen", "mirror", "wrong", "A", "G")


def target(x, label, variant):
    """Independently parse the two input tables. All offsets are physical, zero-based."""
    require(variant in VARIANTS, "unknown variant")
    first = re.findall(r"Box (.) belongs to (.)\.", x["first"])
    second = re.findall(r"Box (.) has code (.)\.", x["second"])
    left, people = map(list, zip(*first))
    right, digits = map(list, zip(*second))
    names = sorted(people)
    r, u = x["focus_rows"]
    controls = [j for j in range(4) if j not in (r, u)]
    vocab = BOX[x["vocab"]]
    require(sorted(left) == sorted(right) == list(vocab) and
            [digits[right.index(left[people.index(n)])] for n in names] == label["truth"],
            "base table disagrees with truth")
    questions = list(x["questions"])
    focus = list(x["focus_questions"])
    if variant in PERSON:
        # The physical question pair stays fixed under s; the second table is absent.
        cand = vocab
        answers = [left[people.index(n)] for n in names]
        questions = [f"Which box belongs to {n}?" for n in names]
        sign = label["s"]
    elif variant == "askv":
        # Anchor questions at the two unswapped box identities, NOT at sorted persons.
        cand = "5678"
        answers = [digits[right.index(box)] for box in vocab]
        questions = [f"What is the code of box {box}?" for box in vocab]
        sign = label["t"]
        focus = [vocab.index(right[j]) for j in (r,u)]
        if sign < 0:
            focus.reverse()
    else:
        cand = "0129" if variant == "newdigits" else "5678"
        digits = [cand["5678".index(v)] for v in digits]
        if variant == "repeat":
            digits[controls[0]] = digits[r]
        if variant == "nondonor":
            i, j = controls
            people[i], people[j] = people[j], people[i]
        if variant == "reword":
            questions = [f"Which code does {n} receive?" for n in names]
        # Unrelated or blank controls are scored against the hidden original target.
        answers = [digits[right.index(left[people.index(n)])] for n in names]
        sign = label["sign"]
    y = [cand.index(v) for v in answers]
    slots = [y[q] for q in focus]
    if sign < 0:
        slots.reverse()
    require(len(set(y)) == (3 if variant == "repeat" else 4) and slots[0] != slots[1],
            "incorrect variant candidate count or focus collapse")
    if variant not in PERSON:
        require(slots == [cand.index(digits[j]) for j in (r,u)], "physical slots drifted")
    return dict(candidates=cand, y=y, focus=focus, slots=slots, sign=sign, questions=questions)


def repeated_constraints(scores, y):
    """Common column offsets for a many-to-one truth map; never run 4! assignment.

    For every truth t_i and every wrong candidate j the desired margin beta
    requires b[j] <= b[t_i] + z[i,t_i] - z[i,j] - beta. Merge repeated
    directed edges by their minimum cost. An unused candidate remains a sink.
    The minimum mean directed cycle bounds beta above. Relax all constraints
    from a zero super-source and verify an attaining offset on the original rows.
    """
    z, y = np.asarray(scores, float), np.asarray(y)
    n = len(z)
    require(z.shape == (n,4,4) and y.shape == (n,4) and np.isfinite(z).all() and
            all(len(set(v)) == 3 for v in y), "expected three distinct truth values per table")
    r = np.arange(n)
    gap = z[r[:,None], IDX, y][:,:,None] - z
    gap[r[:,None], IDX, y] = np.inf
    edges = np.full_like(z, np.inf)
    for i in range(4):
        edges[r, y[:,i]] = np.minimum(edges[r, y[:,i]], gap[:,i])
    costs = np.stack([edges[:, c, c[1:]+c[:1]].mean(1) for c in CYCLES], axis=1)
    beta = costs.min(1)
    require(np.isfinite(beta).all(), "no finite directed cycle on used candidates")
    bounds = edges - beta[:,None,None]
    b = np.zeros((n,4))
    for _ in range(3):
        b = np.minimum(b, (bounds+b[:,:,None]).min(1))
    achieved = (gap+b[r[:,None], y][:,:,None]-b[:,None,:]).min((1,2))
    require(np.allclose(beta, achieved, atol=1.e-10, rtol=1.e-10),
            "difference-constraint witness failed")
    m = gap.min((1,2))
    return dict(n=n, strict_all=int((m>0).sum()), strict_offset_feasible=int((beta>0).sum()),
                offset_only=int(((m<=0)&(beta>0)).sum()), infeasible=int((beta<=0).sum()),
                unshifted_margin=distribution(m), best_uniform_margin=distribution(beta),
                max_witness_error=float(np.abs(beta-achieved).max()),
                wrong_columns_per_question=3, matching_applied=False)


def inputs(file, items, supplemental=False):
    """One row per variant/arm/input. Preserve the one-token and exact-stop protocols."""
    by_variant = defaultdict(lambda: defaultdict(dict))
    identities = defaultdict(set)
    with file.open("rb") as fp:
        for line in fp:
            if not line.strip():
                continue
            row = json.loads(line)
            arm, key = row["arm"], row["id"]
            if supplemental and arm not in CORE+STRONG:
                continue
            v = row["variant"] if not supplemental else "text"
            require(v in VARIANTS and key in items and row["status"] == "ok", "bad variant row")
            require(key not in by_variant[v][arm], f"duplicate {v}/{arm}")
            identities[v].add(tuple(row[f] for f in ("model", "modality", "run_id")))
            for name, kind in (("answers", str), ("stopped", bool), ("first", str)):
                q = row[name]
                require(type(q) is list and len(q) == 4 and all(type(s) is kind for s in q),
                        f"bad {name} in {v}/{arm}")
            for name, shape in (("scores",(4,4)), ("outside",(4,))):
                a = np.asarray(row[name])
                require(a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(),
                        f"bad {name} in {v}/{arm}")
            fields = ("answers", "stopped", "first", "scores", "outside", "candidate_text",
                      "cand", "first_id", "tokens")
            by_variant[v][arm][key] = {k:row[k] for k in fields if k in row}
    require(by_variant and all(len(groups)==1 for groups in identities.values()),
            "no observations or mixed groups within variant")
    return by_variant, {v:next(iter(g)) for v,g in identities.items()}


def responses(entries, targets, variant):
    fields = lambda k: [row[k] for row in entries]
    cand = [r["candidates"] for r in targets]
    for row, alphabet in zip(entries, cand):
        if "candidate_text" in row:
            require("".join(row["candidate_text"]) == alphabet, "wrong candidate column order")
    def encode(data):
        return np.asarray([[v.index(s) if len(s) == 1 and s in v else -1 for s in q]
                           for v,q in zip(cand,data)])
    text = [[s.strip() for s in q] for q in fields("answers")]
    stopped, first = np.array(fields("stopped")), encode(fields("first"))
    alias = np.zeros_like(first, dtype=bool)
    if any("first_id" in r for r in entries):
        require(all("first_id" in r and "cand" in r for r in entries), "partial token IDs")
        for i,r in enumerate(entries):
            ids = r["cand"]
            require(len(set(ids)) == len(ids) == len(r["first_id"]) == 4, "bad token ID list")
            exact = np.array([ids.index(v) if v in ids else -1 for v in r["first_id"]])
            require(np.all((exact < 0) | (exact == first[i])), "token candidate roundtrip failed")
            alias[i] = (exact != first[i])
            first[i] = exact
    decoded = encode(text)
    pred = np.where(stopped, decoded, -1)
    z, ext = np.asarray(fields("scores"), float), np.asarray(fields("outside"), float)
    y, focus, pair, sign = [np.array([r[k] for r in targets])
                            for k in ("y", "focus", "slots", "sign")]
    other = np.array([[j for j in range(4) if j not in i] for i in focus])
    n = len(y)
    r = np.arange(n)
    score = z[r[:,None], IDX, y]
    competitor = np.where(IDX != y[:,:,None], z, -np.inf).max(2)
    strict = score > competitor
    local = take(z, focus)
    a,c = pair.T
    ell = local[r,:,a]-local[r,:,c]
    b, d = ell.mean(1), (ell[:,0]-ell[:,1])/2
    margin = sign*d - np.abs(b)
    inside = (IDX != a[:,None]) & (IDX != c[:,None])
    outside_pair = np.where(inside[:,None,:], local, -np.inf).max(2)
    o4 = (take(score, focus) - outside_pair).min(1)
    ov = (take(score, focus) - np.maximum(outside_pair, take(ext, focus))).min(1)
    require(np.allclose(np.minimum(margin, o4), take(score-competitor, focus).min(1),
                        atol=1.e-10, rtol=1.e-10), "variant pair margin failed")
    echoed = np.asarray([[q in s for q,s in zip(t["questions"], ans)]
                         for t,ans in zip(targets,text)])
    nondigit = np.asarray([[bool(s) and s[0] not in "0123456789" for s in ans] for ans in text])
    same_value_set = (pred[:,:,None] == y[:,None,:]).any(2)
    format_flags = dict(stopped=stopped, stopped_candidate=pred>=0, stopped_displayed=same_value_set,
                        unstopped_candidate=(decoded>=0) & ~stopped, empty=np.array(text)=="",
                        question_repeated=echoed, nondigit_initial=nondigit, first_outside=first<0,
                        candidate_text_alias=alias,
                        first_right_short_wrong=(first==y)&(pred!=y),
                        first_wrong_short_right=(first!=y)&(pred==y))
    good = pred == y
    token_sequences = None
    if any("tokens" in r for r in entries):
        require(all("tokens" in r for r in entries), "incomplete generated tokens")
        tokens = fields("tokens")
        require(all(len(row)==4 and all(isinstance(s,list) and 1<=len(s)<=8 for s in row)
                    for row in tokens), "bad generated lengths")
        token_sequences = np.empty(pred.shape, dtype=object)
        for i,row in enumerate(tokens):
            for j,seq in enumerate(row):
                token_sequences[i,j] = tuple(seq)
    return dict(good=good, fg=take(good,focus), control=take(good,other), first=first==y,
                foil=take(pred,focus)==take(y,focus)[:,::-1], strict=strict, margin=margin,
                b=b, d=d, signed_d=sign*d, sign=sign, o4=o4, ov=ov, format_flags=format_flags,
                z=z, pred=pred, y=y, outside=ext, stopped=stopped, decoded=decoded, tokens=token_sequences,
                matched=(repeated_constraints(z,y) if variant=="repeat" else match(z,y)["counts"]))


def counts(x, mask):
    return dict(questions=int(mask.sum())*4, focus_questions=int(mask.sum())*2,
                **{k:int(x[k][mask].sum()) for k in ("good","fg","control","foil","strict","first")},
                tables_all=int(x["good"][mask].all(1).sum()),
                focus_both=int(x["fg"][mask].all(1).sum()),
                stopped_candidate=int(x["format_flags"]["stopped_candidate"][mask].sum()))


def describe(x, variant):
    mask = x["sign"] > 0
    number = np.tile(np.repeat([True,False], 4), len(mask)//8)
    result = {key:counts(x,b) for key,b in (("all",np.ones_like(mask)), ("positive",mask),
                                             ("negative",~mask), ("number",number), ("letter",~number))}
    result["format"] = {k:int(v.sum()) for k,v in x["format_flags"].items()}
    result["focus_margins"] = {k:distribution(x[k]) for k in ("b","d","signed_d","margin","o4","ov")}
    result["focus_margins"]["minv"] = distribution(np.minimum(x["margin"],x["ov"]))
    result["focus_margins"]["min4"] = distribution(np.minimum(x["margin"],x["o4"]))
    result["focus_margins"]["to_generation"] = paired(x["margin"]>0, x["fg"].all(1))
    result["constraints" if variant=="repeat" else "matching"] = x["matched"]
    if variant not in PERSON and variant != "askv":
        result["quartets"] = dict(T=distribution(x["signed_d"].reshape(-1,4).mean(1)),
                                   R=distribution(x["d"].reshape(-1,4).mean(1)),
                                   worst=distribution(x["margin"].reshape(-1,4).min(1)))
    return result


def compare(x, y):
    """Same eight cells per matched parent, preserving physical question order."""
    ps = sorted(x["parents"] & y["parents"])
    require(ps, "empty paired panel")
    def select(side):
        indices = np.concatenate([np.arange(8)+side["index"][p]*8 for p in ps])
        return {k:side[k][indices] for k in
                ("fg","foil","good","control","first","signed_d","pred","d","sign")}
    a,b = select(x), select(y)
    require(np.array_equal(a["sign"],b["sign"]), "incompatible question orientation")
    out = dict(paired_parents=len(ps), before_only=len(x["parents"])-len(ps),
               after_only=len(y["parents"])-len(ps),
               **{k:paired(a[k], b[k]) for k in ("fg","foil","good","control","first")})
    for positive, label in ((True,"positive"), (False,"negative")):
        mask = (a["sign"]>0) == positive
        out[label] = paired(a["fg"][mask],b["fg"][mask])
    out["signed_d_change"] = distribution(b["signed_d"] - a["signed_d"])
    out["recipient_to_foil"] = int((a["fg"] & b["foil"]).sum())
    out["foil_to_recipient"] = int((a["foil"] & b["fg"]).sum())
    flip = a["d"]*b["d"] < 0
    out["strict_d_flips"] = int(flip.sum())
    out["foil_on_flips"] = paired(a["foil"][flip], b["foil"][flip])
    cols = {}
    for k in ("good","fg","foil","signed_d"):
        cols[k] = b[k].reshape(len(ps),-1).mean(1) - a[k].reshape(len(ps),-1).mean(1)
    return tuple(ps), out, cols


def source_check(data, bit=2):
    """Mirror s (bit 2) or t (bit 1). Only recorded outputs are checkable here."""
    i = np.flatnonzero((np.arange(len(data["z"])) & bit)==0)
    j = i ^ bit
    tokens = data["tokens"]
    return dict(table_pairs=len(i), max_abs_candidate_delta=float(np.abs(data["z"][i]-data["z"][j]).max()),
                changed_token_sequences=int((tokens[i]!=tokens[j]).sum()) if tokens is not None else None,
                max_abs_outside_delta=float(np.abs(data["outside"][i]-data["outside"][j]).max()),
                changed_stops=int((data["stopped"][i]!=data["stopped"][j]).sum()),
                changed_candidate_output=int((data["pred"][i]!=data["pred"][j]).sum()))


def run(root, split, directory, *, baseline=False, output=None, draws=DRAWS):
    items, truth = read_input(root, split)
    keys, parents, strata, selected = layout(items, truth)
    by_parent = {p:keys[i*8:i*8+8] for i,p in enumerate(parents)}
    by_stratum = dict(zip(parents,strata))
    expected_deep = {parents[i] for i in selected}
    source = directory / "variants.jsonl"
    hashes = {source:digest(source)}
    panels, identities = inputs(source,items)
    if baseline:
        file = directory / "observations.jsonl"
        hashes[file] = digest(file)
        native, ids = inputs(file,items,supplemental=True)
        panels["baseline"] = native["text"]
        identities["baseline"] = ids["text"]
    require(len({group[0] for group in identities.values()})==1, "different models in one run")
    data, stats, scope = {}, {}, {}
    for label, arms in panels.items():
        variant = "text" if label == "baseline" else label
        require("N" in arms, f"{label} missing N")
        expected = expected_deep if split=="dev" and variant in DEEP else set(parents)
        domain = {items[k]["parent"] for k in arms["N"]}
        ordered = sorted(domain)
        selected_keys = [k for p in ordered for k in by_parent[p]]
        require(all(set(rows)==set(selected_keys) for rows in arms.values()),
                f"{label} has incomplete parents or mismatched arms")
        target_rows = [target(items[k],truth[k],variant) for k in selected_keys]
        for i in range(0,len(target_rows),4):
            for key in ("slots","focus","candidates"):
                require(all(t[key] == target_rows[i][key] for t in target_rows[i:i+4]),
                        "focus or physical order changed within a quartet")
        scope[label] = dict(group=identities[label], n_parents=len(domain), n_tables=len(selected_keys),
                            expected_parents=len(expected), missing=len(expected-domain),
                            extra=len(domain-expected), complete=domain==expected,
                            strata=dict(Counter(by_stratum[p] for p in ordered)),
                            all_arms_paired=True, panels="deep" if len(expected)<len(parents) else "full",
                            sign="s" if variant in PERSON else "t" if variant=="askv" else "s*t",
                            hidden_reference=variant in HIDDEN)
        if variant=="bridge":
            scope[label]["missing_arms"] = sorted(set(BRIDGE_ARMS) - set(arms))
        stats[label] = {}
        for arm, entries in sorted(arms.items()):
            scored = responses([entries[k] for k in selected_keys], target_rows, variant)
            scored.update(parents=domain,index={p:i for i,p in enumerate(ordered)})
            data[label,arm] = scored
            row = describe(scored, variant)
            if (variant,arm)==("bridge","cut") or variant in ("blank","blank_askp","askv"):
                row["mirror_s_check"] = source_check(scored)
            if variant in PERSON:
                row["mirror_t_check"] = source_check(scored,bit=1)
            stats[label][arm] = row

    comparisons, groups = {}, defaultdict(dict)
    def contrast(left,right):
        if left not in data or right not in data:
            return
        name = ".".join(left)+"_to_"+".".join(right)
        if name in comparisons:
            return
        ps, detail, cols = compare(data[left],data[right])
        comparisons[name] = detail
        for k,v in cols.items():
            groups[ps][name+"/"+k] = v
    for v, arms in panels.items():
        for arm in arms:
            if arm!="N":
                contrast((v,"N"),(v,arm))
        for a,b in (("A","G"),("Vswap","Kswap"),("C4","Row"),("C4","Digit")):
            contrast((v,a),(v,b))
    for a,b in (("one","two"),("cut","one"),("cut","two"),("two","reopen"),("two","A"),("two","G"),
                ("two","mirror"),("wrong","mirror"),("cut","reopen")):
        contrast(("bridge",a),("bridge",b))
    between = [("blank_askp","image_askp"), ("askp","image_askp"), ("blank","image"),
               ("image","full"), ("pad","indent")]
    for src in ("text","baseline"):
        between.extend((src,v) for v in panels if v!=src and v not in PERSON+("askv","baseline"))
    for v,w in between:
        if v in panels and w in panels:
            for arm in sorted(set(panels[v]) & set(panels[w])):
                contrast((v,arm),(w,arm))
    for ps, cols in groups.items():
        layers = [by_stratum[p] for p in ps]
        balanced = len(set(layers))==12 and len(set(Counter(layers).values()))==1
        if balanced:
            est = infer(cols,layers,draws=draws,family=(),
                        units_logit={k for k in cols if k.endswith("/signed_d")})
        else:
            est = {k:dict(mean=float(x.mean()), unavailable="incomplete design strata")
                   for k,x in cols.items()}
        for key,row in est.items():
            name,metric = key.rsplit("/",1)
            comparisons[name].setdefault("paired_estimates",{})[metric] = row
    out = dict(split=split, draws=draws, seed=SEED, coverage=scope, variants=stats, paired=comparisons,
               notes=dict(scope="Supplemental descriptive outcomes only. Intervals resample paired parents.",
                   orientation="positive/negative follows each variant's sign in coverage. "
                               "askp asks sorted persons, askv asks boxes in candidate order.",
                   foil="Other focus answer, not a mirror-donor outcome on the single-table tasks.",
                   format="Exact stopped answer after stripping. Nondigit initial includes legal letter replies. "
                          "question_repeated means exact question substring. stopped_displayed counts the "
                          "target value set, including hidden-reference labels on blank controls.",
                   repeat="Min-mean cycle over true-to-wrong difference constraints, including unused "
                          "candidate in every inequality and direct verification of attaining offsets.",
                   bridge="N direct, one/two fixed transfers; labels cut/reopen/mirror/wrong are recorded "
                          "controls. Output equality alone cannot establish attention mask integrity.",
                   source_check="Candidate scores, max outside logits, stops, candidate codes and "
                                "generated sequences when present. First uses token IDs when available.",
                   paired="Effects are after minus before. Comparisons use the intersection of complete "
                          "parents. Unbalanced subsets have no design-stratified inference.",
                   keys="good=all correct responses, fg=focus correct, control=other correct, "
                        "strict=strict within four, first=decoded first correct, margin=yd-|b|, "
                        "o4/ov=strongest non-pair competition, min4/minv=min(margin,o).",
                   quantiles=[0,.05,.25,.50,.75,.95,1]))
    for file,h in hashes.items():
        require(h==digest(file), "variant observations changed during scoring")
    folder = output or directory
    folder.mkdir(parents=True,exist_ok=True)
    dump(folder / "extra.json",out)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("split",choices=("dev","xfer"))
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    result = run(args.root,args.split,args.run_dir,baseline=args.baseline,output=args.output)
    print(json.dumps(result["coverage"],allow_nan=False))
