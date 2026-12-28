"""Local strict paired lookup scoring. No target is stored in either inference artifact."""
from pathlib import Path
from functools import lru_cache
from statistics import mean
from zipfile import ZipFile
from hashlib import sha256
from collections import Counter
from itertools import product
import argparse
import json
import re

HERE = Path(__file__).resolve().parent
ZIP = HERE / "pair64.zip"
DATA = HERE / "pair64.json"
SHA_ZIP = "d686361ccd41e5034f0d34b8b1af92832a9ff07c8e9ec740c18d35f93174b6f3"
SHA_DATA = "99096f30ec08694283d61664b6d83e57042de3a4df0faa318f0d4822bdd0c7a0"
WORDS = {"Apple", "Berry", "Grape", "Guava", "Lemon", "Mango", "Olive", "Peach"}
QUESTION = re.compile(r"What is the number for ([A-Z][a-z]{4})\? Reply with the number only\.")
LINE = re.compile(r"([A-Z][a-z]{4})    ([1-9][0-9]{2})")
WRAPS = {'"': '"', "'": "'", "(": ")", "[": "]", "（": "）", "“": "”", "‘": "’", "`": "`"}
PUNCT = ".!?,;:。！？，；："


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


@lru_cache(maxsize=1)
def labels():
    raw = DATA.read_bytes()
    check(sha256(raw).hexdigest() == SHA_DATA and sha256(ZIP.read_bytes()).hexdigest() == SHA_ZIP,
          "Unexpected input hashes")
    rows = json.loads(raw)
    expected = {}
    balance = Counter()
    numbers = set()
    with ZipFile(ZIP) as z:
        idx = json.loads(z.read("index.json"))
        check(len(idx) == len(rows) == 64 and len(z.infolist()) == 65, "Wrong panel size")
        check(all(x.compress_type == 0 and not x.comment and not x.extra for x in z.infolist()),
              "Unexpected ZIP members")
        for i, (image, row) in enumerate(zip(idx, rows)):
            check(set(row) == {"id", "index", "text", "qid", "q"} and set(image) == {"id", "sha"},
                  "Unexpected inference fields")
            check(row["index"] == i and row["id"] == image["id"] == str(i)
                  and row["qid"] == f"pair64:{i:03d}", "Mismatched identities")
            check(image["sha"] == sha256(z.read(f"{i}.jpg")).hexdigest(), "Incorrect image bytes")
            q = QUESTION.fullmatch(row["q"])
            matches = [LINE.fullmatch(x) for x in row["text"].split("\n")]
            check(q and len(matches) == 8 and all(matches), "Invalid table or question")
            names = [m[1] for m in matches]
            nums = [m[2] for m in matches]
            check(set(names) == WORDS and len(set(nums)) == 8, "Repeated entry")
            pos = names.index(q[1])
            balance[q[1], pos] += 1
            numbers.update(nums)
            expected[row["qid"]] = nums[pos]
    check(balance == Counter(product(WORDS, range(8))) and len(numbers) == 512, "Unbalanced panel")
    return expected


def normalize(text):
    if not isinstance(text, str):
        raise TypeError("Prediction must be a string")
    s = text.strip()
    if s and s[-1] in PUNCT:
        s = s[:-1].strip()
    if len(s) > 1 and WRAPS.get(s[0]) == s[-1]:
        s = s[1:-1].strip()
    return s if re.fullmatch("[1-9][0-9]{2}", s) else None


def score_id(qid, text):
    return int(labels()[qid] == normalize(text))


def evaluate(predictions):
    check(set(predictions) == set(labels()), "Missing or extra IDs")
    per_image = {k: score_id(k, predictions[k]) for k in labels()}
    return {"n_images": 64, "n_questions": 64, "mean": mean(per_image.values()), "per_image": per_image}


def read_predictions(path):
    data = {}
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                check(obj["id"] not in data, "Duplicate ID")
                data[obj["id"]] = obj["pred"]
    return data


def verify():
    check(evaluate(labels())["mean"] == 1, "Expected perfect self-score")
    for qid, n in labels().items():
        for p in (n, " " + n + "\n", n + ".", "（" + n + "）", '"' + n + '".', n + "。"):
            check(score_id(qid, p) == 1, "Correct answer rejected")
        for p in (str(100 + (int(n) - 99) % 900), "", "-" + n, n + ".0", n + "%",
                  "Answer: " + n, n + "\n" + n, n + "0", n + "..."):
            check(score_id(qid, p) == 0, "Incorrect answer accepted")
    print("PASS 64 paired identities, 512 different values, 8x8 target cells, 960 scoring controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--pred", type=Path, help="JSONL with id and pred for one carrier")
    args = parser.parse_args()
    if args.verify:
        verify()
    if args.pred:
        print(json.dumps(evaluate(read_predictions(args.pred)), ensure_ascii=False))
    if not args.pred and not args.verify:
        parser.error("Use --pred or --verify")
