"""Offline DocVQA R6 test panel. Only the ZIP and question sidecar belong in an inference run."""
import argparse
from collections import defaultdict
from functools import lru_cache
import importlib.util
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_STORED
import hashlib

HERE = Path(__file__).resolve().parent
ZIP = HERE / "doc_test96.zip"
INPUTS = HERE / "doc_test96.json"
SHA_ZIP = "2d20f835ee2a2d4a05cb6e4ae488e05bcc7bc08d9db66f0254f9a6f863f412c4"
SHA_Q = "b90bc3f28e07b2982a5f64f6f020415e2144f99095b415c481e6b194e9cff9b2"
SHA_ORDER = "83d1ebff9c030be82838cb68e82805d04d15eae7286291c0265d3d2ee32373d0"
SHA_PARENTS = "f403af7b5a55c656d55678208f4194c448e5d309b5452a85af266a83e4c45636"
SHA_REFS = "80496aae2b13aef371a9523e59667f7fd2de9a73c0911f7ff519faee18209dbb"
RANKS = tuple(range(291, 387))
# Zero-based Parquet rows fixed before extracting any labels.
ROWS = (2011,3285,1063,3121,2213,2331,1476,1412,3173,2295,686,3221,
      3081,242,1862,551,2047,193,87,3166,1977,2887,1158,1523,
      1813,2479,220,156,1514,3279,1373,1563,661,99,1471,1100,
      48,1204,2793,1609,1159,109,1551,2346,2834,614,1996,2612,
      1360,2600,2700,711,128,271,969,42,2012,2739,4,404,
      1362,2022,2550,245,1473,3040,1782,2855,2826,2690,2820,2086,
      1078,1955,1009,267,1201,355,2594,1818,273,1731,2789,1982,
      2810,873,533,1316,2127,2428,694,229,1821,1294,1297,479)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(name, path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Changed helper {path.name}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metric = pinned("_r6doc_metric", HERE.parents[1] / "新文档样本/score_docnew.py",
                "945483378bf9340d147988ef50b88a1eef8d8029fe45f9e9fd599cf437145b5c")
p = pinned("_r6doc_parquet", HERE.parents[1] / "R5/Doc_phase/prepare_phase.py",
           "aa9148035d681336572a4fd875023c8d673bafdb46d4f1b1b2628c817663b940")
score, exact, load_preds = metric.score, metric.exact, metric.load_preds


@lru_cache(None)
def index():
    check(p.digest(ZIP) == SHA_ZIP and p.digest(INPUTS) == SHA_Q, "Wrong input panel")
    with ZipFile(ZIP) as z:
        idx = json.loads(z.read("index.json"))
        check(len(idx) == len(set(ROWS)) == len(ROWS) == 96, "Incomplete input")
        check(len(z.infolist()) == 97 and z.testzip() is None, "Damaged ZIP")
        check(all(f.compress_type == ZIP_STORED and not f.extra and not f.comment
                  for f in z.infolist()), "Unexpected ZIP format")
        for i, row in enumerate(idx):
            check(set(row) == {"id", "qs", "sha"} and row["id"] == str(i), "Invalid page")
            check(len(row["qs"]) == 1 and set(row["qs"][0]) == {"id", "q"}, "Invalid question")
            check(row["qs"][0]["id"].startswith("r6doc:"), "Wrong ID namespace")
            check(p.H(z.read(f"{i}.jpg")) == row["sha"], "Image mismatch")
    check(json.loads(INPUTS.read_bytes()) == [dict(index=i, **r) for i, r in enumerate(idx)],
          "ZIP and question file disagree")
    return idx


def ids():
    return [row["qs"][0]["id"] for row in index()]


@lru_cache(None)
def labels():
    # Verify the fixed input and local shard before projecting answers. No new label file.
    panel = ids()
    cols = ["questionId", "answers", "ucsf_document_id"]
    records = dict(p.read_rows(p.source(), set(ROWS), cols))
    parents = [p.H(records[i]["ucsf_document_id"]) for i in ROWS]
    check(len(set(parents)) == 96 and p.H(p.enc(parents)) == SHA_PARENTS, "Wrong parent")
    refs = {}
    for key, i in zip(panel, ROWS, strict=True):
        r = records[i]
        check(key == "r6doc:" + str(r["questionId"]), "Wrong reference order")
        values = r["answers"]
        check(isinstance(values, list) and values and all(isinstance(v, str) for v in values),
              "Invalid references")
        refs[key] = values
    check(len(refs) == 96 and p.H(p.enc(refs)) == SHA_REFS, "Reference digest mismatch")
    return refs


def score_id(key, text):
    return score(text, labels()[key])


def exact_id(key, text):
    return exact(text, labels()[key])


def evaluate(predictions):
    check(set(predictions) == set(ids()), "Missing or extra question IDs")
    pages = {str(i): score_id(key, predictions[key]) for i, key in enumerate(ids())}
    return dict(n_images=96, n_questions=96, mean=mean(pages.values()),
                exact=mean(exact_id(k, v) for k, v in predictions.items()), per_image=pages)


def verify():
    """Replay metadata, image guards and local score checks without saving or changing a panel."""
    from PIL import Image
    check(p.digest(p.LOCK) == "d35b47cff41e6245e3b015d702b9187bf63543c1e85d937999a5f6141b61c62a",
          "Phase membership changed")
    guards, images, hashes, rgb, projections, ab, r4 = p.make_guards()
    old = [json.loads(f.read_bytes()) for f in (p.OLDLOCK, p.LOCK)]
    for lock in old:
        check(lock["seed"] == p.SEED and lock["r18_projections"] == projections and
              lock["guards"] == {k: p.H(p.enc(sorted(v))) for k, v in guards.items()},
              "Exclusion sources or seed changed")
    prev = old[0]["selected"] + old[1]["selected"]
    check(len(prev) == 192 and not old[1]["skipped_eligible_ranks"], "Wrong old panels")
    pf = p.source()
    cols = ["ucsf_document_id", "ucsf_document_page_no", "questionId", "docId", "data_split"]
    by = defaultdict(list)
    for i, r in enumerate(pf.read(columns=cols).to_pylist()):
        check(r["data_split"] == "train", "Unexpected split")
        by[p.H(r["ucsf_document_id"])].append((i, r))
    banned = set().union(*guards.values(), ab, r4)
    order = sorted(set(by) - banned, key=lambda h: p.H(p.SEED + "/parent/" + h))
    check(len(order) == 402 and p.H(p.enc(order)) == SHA_ORDER, "Changed source order")
    chosen = []
    for rank, parent in enumerate(order[:386], 1):
        # The original protocol orders pages first and then chooses a question within that page.
        group = by[parent]
        page = min({r["ucsf_document_page_no"] for _, r in group},
                   key=lambda a: p.H(f"{p.SEED}/page/{parent}/{a}"))
        row_id, q = min((v for v in group if v[1]["ucsf_document_page_no"] == page),
                        key=lambda v: p.H(p.SEED + "/question/" + str(v[1]["questionId"])))
        if rank <= 192:
            z = prev[rank - 1]
            check((parent, row_id, str(q["questionId"]), q["docId"], str(page)) ==
                  (z["parent"], z["row"], z["qid"].split(":")[1], z["docId"], z["page"]),
                  "Old prefix mismatch")
            hashes.add(z["dhash64"])
            images.add(z["sha"])
            rgb.add(z["rgb"])
        else:
            chosen.append((rank, row_id, q))
    raw = dict(p.read_rows(pf, {i for _, i, _ in chosen}, ["image"]))
    kept, distances, rejected = [], [], []
    ring = pinned("_r5_ring_panel", HERE.parents[1] / "R5/Doc_ring/score_ring.py",
                  "2bf88f21df02f6be542e1ebc2892f0bbb1ba33696ddfbcac1d72b1bede6bba12")
    rank_hash = {}
    for rank, i, q in chosen:
        b = raw[i]["image"]["bytes"]
        h = p.H(b)
        with Image.open(io.BytesIO(b)) as im:
            dh = p.dhash(im)
            rh = p.H(im.convert("RGB").tobytes())
        check(h not in images and rh not in rgb, "Exact duplicate")
        distance = min((dh ^ a).bit_count() for a in hashes)
        if distance <= 2:
            if rank == 217:
                check(distance == (dh ^ prev[177]["dhash64"]).bit_count() == 2, "Changed rank 217")
            elif rank == 290:
                check(distance == 0 and dh == rank_hash[265], "Changed rank 290")
            else:
                raise ValueError(f"Unexpected duplicate at {rank}")
            rejected.append(rank)
            continue
        images.add(h)
        hashes.add(dh)
        rgb.add(rh)
        rank_hash[rank] = dh
        if rank >= 290:
            distances.append(distance)
        kept.append((rank, i, q, h))
    check(rejected == [217, 290], "Changed exclusions")
    for z, expected_rank, row_id, (rank, i, q, h) in zip(
            ring.index(), ring.RANKS, ring.ROWS, kept[:96], strict=True):
        check((expected_rank, row_id, z["sha"], z["qs"][0]["id"]) ==
              (rank, i, h, "docring:" + str(q["questionId"])), "Ring membership mismatch")
    check(tuple(v[0] for v in kept[96:]) == RANKS and tuple(v[1] for v in kept[96:]) == ROWS,
          "Wrong retained source ranks")
    check(len({x["docId"] for x in prev} | {q["docId"] for _, _, q, _ in kept}) == 384,
          "Repeated document page")
    check(len({x["qid"].split(":")[1] for x in prev} | {str(q["questionId"]) for _, _, q, _ in kept}) == 384,
          "Repeated source question")
    questions = dict(p.read_rows(pf, set(ROWS), ["question"]))
    for row, (_, i, q, h) in zip(index(), kept[96:], strict=True):
        check(row["sha"] == h and row["qs"] == [
            dict(id="r6doc:" + str(q["questionId"]), q=questions[i]["question"])], "Changed question")
    result = evaluate({k: ref[0] for k, ref in labels().items()})
    check(result["mean"] == result["exact"] == 1 and score("ab", ["ac"]) == 0, "Metric control")
    print("PASS 288 prior identities, 96 new parents, ranks 217 and 290 excluded, minimum dHash distance",
          min(distances), "and 96 local scoring controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Recheck source order and input identity")
    parser.add_argument("--pred", type=Path, help="JSONL records with id and pred")
    args = parser.parse_args()
    if args.verify:
        verify()
    if args.pred:
        print(json.dumps(evaluate(load_preds(args.pred)), ensure_ascii=False))
    if not args.pred and not args.verify:
        parser.error("Use --verify or --pred")
