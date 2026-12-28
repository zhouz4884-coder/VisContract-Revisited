"""CPU-only independent checks of IssueB and ReadB. Run with Python 3.11+ and numpy.
Prints aggregate measures and anonymous page positions. Never writes to the study.
"""
import sys
sys.dont_write_bytecode = True
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
R6 = HERE.parents[1]
R = R6 / "results"
sys.path[:0] = [str(R6.parent / "R5/Doc_phase"), str(R6.parent / "第二任务")]
import score_phase as doc
import score_confirm96 as scene

SEED = 6122811
FILES = {
    "IssueB": "1bdc6e18616f8e25ce37161ed49f0e0a1faa1e5c9528c2763f746e502de7c633",
    "ReadB": "12ffb07482c491523ee39fb54822638b279f7ce6f8f2f72946b5fd6c2d512a4b",
    "PriceB": "c58e4bdc27f6c257094c98734f9587fde98fb3c65faf13f25b4ff4ddc3a6da35",
    "PriceFixB": "fe1672e752ec466eafa2422cb67695cb0fa8e9da21ee4b98233c3086e6be8e32",
}
OWNER = [i if i < 15 else (14 if i % 5 == 4 else 13) for i in range(35)]
PRICE = [2048 if i in (4, 9, 14) else 1024 for i in range(15)]
ACTIONS = sorted(c for n in range(3, 7) for c in combinations(range(15), n)
                 if sum(PRICE[i] for i in c) == 6144)
LATE = ["reader_19", "reader_24", "reader_29", "reader_34"]
ALL = ["only_self", *LATE]
ARMS = ["structural", "exchange", "joint", "writer"]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def load(name):
    blob = (R / (name + ".json")).read_bytes()
    assert digest(blob) == FILES[name]
    data = json.loads(blob)
    def packed(x):
        return digest((json.dumps(x, ensure_ascii=False, indent=1) + "\n").encode())
    assert packed(data["env"]) == data["attestation"]["env"]
    assert [packed(x) for x in data["items"]] == data["attestation"]["items"]
    return data


def allocate(cal):
    """Independent enumeration, with lexicographic tie-break. All 2,608 feasible choices."""
    single = np.mean([c["read"] for c in cal], axis=0)
    source = np.mean([c["source"] for c in cal], axis=0)
    readers = np.bincount(OWNER, weights=single, minlength=15)
    def choose(v):
        return list(min(ACTIONS, key=lambda a: (-sum(float(v[i]) for i in a), a)))
    return {"writer": choose(single[:15]), "read": choose(readers), "joint": choose(source)}


def bootstrap_calibration(cal):
    """Conditional on this fixed bank. Recompute action, never fit to evaluation answers."""
    actions = np.zeros((len(ACTIONS), 15))
    for j, ids in enumerate(ACTIONS):
        actions[j, list(ids)] = 1
    ix = np.random.default_rng(SEED).integers(12, size=(10000, 12))
    per_read = np.array([c["read"] for c in cal])[ix].mean(1)
    profiles = dict(writer=per_read[:, :15],
                    read=np.stack([per_read[:, np.array(OWNER) == i].sum(1) for i in range(15)], axis=1),
                    joint=np.array([c["source"] for c in cal])[ix].mean(1))
    fitted = allocate(cal)
    chosen = {}
    result = {}
    for k, v in profiles.items():
        which = np.concatenate([(part @ actions.T).argmax(1) for part in np.array_split(v, 20)])
        chosen[k] = which
        result[k] = dict(kept14=int(actions[which, 14].sum()),
                         same_layout=int((which == ACTIONS.index(tuple(fitted[k]))).sum()))
    result["read_joint_same"] = int((chosen["read"] == chosen["joint"]).sum())
    return result


def calibration(before, after):
    assert len(ACTIONS) == 2608
    prev, cal = before["env"]["cal"], after["env"]["cal"]
    assert len(prev) == len(cal) == 12
    assert [x["src"] for x in prev] == [x["src"] for x in cal]
    assert [x["qid"] for x in prev] == [x["qid"] for x in cal]
    fits = [allocate(v) for v in (prev, cal)]
    for obj, fit in zip((before, after), fits):
        assert all(obj["env"]["policy"]["sets"][k] == v for k, v in fit.items())
    unchanged = [i for i, (x, y) in enumerate(zip(prev, cal))
                 if x["read"] == y["read"] and x["source"] == y["source"]]
    assert unchanged == [0, 1, 3, 4, 5, 7, 9, 11]
    loo = [allocate(cal[:i] + cal[i+1:]) for i in range(12)]
    rates = {k: dict(kept14=sum(14 in c[k] for c in loo),
                     same_layout=sum(c[k] == fit for c in loo)) for k, fit in fits[1].items()}
    return dict(feasible=len(ACTIONS), old=fits[0], fixed=fits[1], unchanged_indices=unchanged,
                unchanged_fit=allocate([cal[i] for i in unchanged]), leave_one_out=loo, counts=rates,
                loo_read_joint_same=sum(c["read"] == c["joint"] for c in loo),
                bootstrap_10000=bootstrap_calibration(cal))


def panel(w, r, price):
    lengths = json.loads((R6 / "query_lengths.json").read_bytes())
    assert w["attestation"]["env"] == r["env"]["origin"]
    assert w["env"]["calibration"] == price["attestation"]["env"]
    assert w["env"]["prior"]["owner"] == OWNER and w["env"]["prior"]["price"] == PRICE
    assert all(w["env"][k] == r["env"][k] for k in
               ("prior", "config", "code", "engine", "script", "version", "weight_files"))
    assert r["env"]["vision_removed"]
    assert all(sum(PRICE[i] for i in v) == 6144 for v in w["env"]["selection"].values())
    excluded = {x["src"] for x in price["items"] + price["env"]["cal"]}
    assert len(lengths) == len(w["items"]) == len(r["items"]) == 144
    pages, ids, binary = set(), set(), set()
    groups = defaultdict(list)
    for j, (page, read, lens) in enumerate(zip(w["items"], r["items"], lengths)):
        tag, index = ("doc", j) if j < 96 else ("text", j-96)
        scorer = doc if tag == "doc" else scene
        raw = scorer.index()[index]
        assert (page["set"], page["index"], page["src"]) == (tag, index, raw["sha"])
        assert page["src"] not in (pages | excluded)
        pages.add(page["src"])
        assert lens["index"] == f"p{j:04d}" and len(lens["sha"]) == 64
        n, m, s = page["N"], page["m"], page["s"]
        assert m == (n+15)//16 and s == 5 and page["dense"] == 18432*(n+s)
        for name in ARMS:
            v = page["storage"][name]
            assert v["header"] == 360 and v["charged"] == 6144*n + 12288*m
            assert v["bytes"] == v["charged"] + 92520
            assert read["storage"][name] == {k: v[k] for k in ("sha", "bytes")}
            binary.add(v["sha"])
        assert len(page["rows"]) == len(read["rows"]) == len(raw["qs"]) == len(lens["length"])
        for q, (a, b, original) in enumerate(zip(page["rows"], read["rows"], raw["qs"])):
            uid = a["qid"]
            assert uid == b["qid"] == original["id"] and uid not in ids
            ids.add(uid)
            answers = dict(a["diag"])
            # 'all_thin' in the raw writer records means only owners 4 and 9 retain full rows.
            if "all_thin" in answers:
                answers["only_4_9"] = answers.pop("all_thin")
            assert "only_4_9" in answers and answers["dup"] == answers["bf"]
            answers.update(b["answers"])
            v = {k: 100*float(scorer.score_id(uid, u["text"])) for k, u in answers.items()}
            groups[tag].append(dict(page=page["src"], pos=[index, q], n=lens["length"][uid],
                                    scores=v, outputs=answers))
    assert (len(ids), len(binary)) == (192, 576)
    return groups


def ci(paired):
    # The adversary chooses a reader for each QUESTION before clustering the paired gap by image.
    x = np.asarray([np.mean(paired[i]) for i in sorted(paired)])
    draws = np.random.default_rng(SEED).integers(len(x), size=(50000, len(x)))
    vals = x[draws].mean(1)
    lo, hi, lo6, hi6 = np.quantile(vals, [.025, .975, .025/6, 1-.025/6])
    return dict(delta=float(x.mean()), pointwise95=[float(lo), float(hi)],
                six_way_sensitivity=[float(lo6), float(hi6)])


def report(rows):
    scores = [x["scores"] for x in rows]
    def contrast(pos, neg):
        pairs = defaultdict(list)
        for x in rows:
            v = x["scores"]
            pairs[x["page"]].append(min(v[k] for k in pos) - v[neg])
        return ci(pairs)
    # Require full credit on baseline plus each isolated intervention; zero on the group.
    late = [x for x in rows if min(x["scores"][k] for k in ["bf", *LATE]) == 100
            and x["scores"]["only_readers"] == 0]
    strong = [x for x in late if x["scores"]["only_self"] == 100 and x["scores"]["one_source"] == 0]
    same = [x for x in strong if all(x["outputs"][k] == x["outputs"]["bf"] for k in ALL)]
    files = [x for x in strong if [x["scores"][k] for k in ARMS] == [100, 0, 100, 0]]
    assert all(x["n"] != 33 and all(x["outputs"][k]["eos"]
               for k in ["bf", *ALL, "one_source", "only_readers"]) for x in strong)
    def cases(seq):
        return {"n_questions": len(seq), "n_pages": len({x["page"] for x in seq}),
                "page_question_zero_based": [x["pos"] for x in seq]}
    return dict(n_questions=len(rows), n_pages=len({x["page"] for x in rows}),
                score={k: float(np.mean([v[k] for v in scores])) for k in scores[0]},
                file_contrasts={a+"-"+b: contrast([a], b) for a,b in [
                    ("structural", "exchange"), ("joint", "writer"), ("structural", "joint")]},
                worst_late_minus_group=contrast(LATE, "only_readers"),
                worst_of_five_minus_group=contrast(ALL, "one_source"),
                strict_late=cases(late), strict_five=cases(strong),
                strict_five_same_output=cases(same), strict_five_and_files=cases(files))


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    writer, reader, before, after = map(load, FILES)
    groups = panel(writer, reader, after)
    return dict(input_sha256=FILES, seed=SEED, calibration=calibration(before, after),
                panels={k: report(v) for k, v in groups.items()})


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
