"""Offline DocVQA ring panel. Only the ZIP and question sidecar belong in an inference run."""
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
ZIP = HERE / "doc_ring96.zip"
INPUTS = HERE / "doc_ring96.json"
SHA_ZIP = "f3a789177accc7e8d08e33d9388499ef4f224f4a54d67234d44b61fb67f3ae49"
SHA_Q = "0c045a641075d6ce5d88e64796e50b9c2996bfbbafac08849dd5fae71c913f0c"
SHA_ORDER = "83d1ebff9c030be82838cb68e82805d04d15eae7286291c0265d3d2ee32373d0"
SHA_PARENTS = "e970c395777fbf42febc0f95e7ff33fdd83126df5f7e4cb99f95be3dfdf29c87"
SHA_REFS = "089ad83c3a42bf1edb2967b754a745c1dff205400f8ed96b226243e2832fb256"
RANKS = tuple(i for i in range(193, 290) if i != 217)
# Zero-based Parquet rows fixed before extracting any labels.
ROWS=(119,3048,2618,2956,2021,1768,1361,1433,3011,1726,1185,2374,
      977,1309,2860,382,1474,284,11,1067,3258,2631,394,417,
      2029,1333,2565,1496,3008,1947,85,2197,2728,1644,3098,3212,
      3102,1357,2764,1986,2542,2266,1179,2656,1963,2587,784,3004,
      113,2390,276,3287,1692,1847,2787,27,137,1672,2484,117,
      1265,387,62,1552,1809,3006,1467,3172,1493,1649,161,2506,
      2595,2421,59,3136,1760,2357,1902,147,2731,262,303,1122,
      1449,1941,1992,1175,1443,170,2307,1999,2857,2041,207,3132)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(name, path, digest):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Changed helper {path.name}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metric = pinned("_ring_metric", HERE.parents[1] / "新文档样本/score_docnew.py",
                "945483378bf9340d147988ef50b88a1eef8d8029fe45f9e9fd599cf437145b5c")
p = pinned("_ring_parquet", HERE.parent / "Doc_phase/prepare_phase.py",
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
            check(row["qs"][0]["id"].startswith("docring:"), "Wrong ID namespace")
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
        check(key == "docring:" + str(r["questionId"]), "Wrong reference order")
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
    for rank, parent in enumerate(order[:289], 1):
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
    kept, distances = [], []
    for rank, i, q in chosen:
        b = raw[i]["image"]["bytes"]
        h = p.H(b)
        with Image.open(io.BytesIO(b)) as im:
            dh = p.dhash(im)
            rh = p.H(im.convert("RGB").tobytes())
        check(h not in images and rh not in rgb, "Exact duplicate")
        distance = min((dh ^ a).bit_count() for a in hashes)
        if distance <= 2:
            check(rank == 217 and distance == (dh ^ prev[177]["dhash64"]).bit_count() == 2,
                  "Unexpected duplicate")
            continue
        images.add(h)
        hashes.add(dh)
        rgb.add(rh)
        distances.append(distance)
        kept.append((rank, i, q, h))
    check(tuple(v[0] for v in kept) == RANKS and tuple(v[1] for v in kept) == ROWS,
          "Wrong retained source ranks")
    check(len({x["docId"] for x in prev} | {q["docId"] for _, _, q, _ in kept}) == 288,
          "Repeated document page")
    check(len({x["qid"].split(":")[1] for x in prev} | {str(q["questionId"]) for _, _, q, _ in kept}) == 288,
          "Repeated source question")
    questions = dict(p.read_rows(pf, set(ROWS), ["question"]))
    for row, (_, i, q, h) in zip(index(), kept, strict=True):
        check(row["sha"] == h and row["qs"] == [
            dict(id="docring:" + str(q["questionId"]), q=questions[i]["question"])], "Changed question")
    result = evaluate({k: ref[0] for k, ref in labels().items()})
    check(result["mean"] == result["exact"] == 1 and score("ab", ["ac"]) == 0, "Metric control")
    print("PASS 192 prior identities, 96 new parents, rank 217 excluded, minimum dHash distance",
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
