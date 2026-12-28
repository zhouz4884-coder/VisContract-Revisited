"""Build only IDs and an anonymous local audit file from two public, pinned inputs."""
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import json
import re

from tokenizers import Tokenizer
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
        "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        732610, "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91")
TOK = ("https://huggingface.co/whynlp/tinyllama-lckv-w10-ft-250b/resolve/28759c8c468bcd9398be648f00e460839ffb8d02/tokenizer.json",
       3619016, "c88bda6bdd84543eadebdf4bd2ec325ae43b71a3ff1fead6a766562c00b29bd8")
SEED = "R7/W10/wiki2-raw-test/v1/20261228"
WIDTH = 145


def sha(b):
    return sha256(b).hexdigest()


def get(spec):
    url, size, check = spec
    for _ in range(4):
        try:
            with urlopen(url, timeout=35) as f:
                raw = f.read(size+1)
            if len(raw) != size or sha(raw) != check:
                raise ValueError("Identity mismatch")
            return raw
        except Exception as ex:
            reason = ex
    raise reason


def priority(*parts):
    return sha("/".join([SEED, *map(str, parts)]).encode())


def write(name, obj):
    raw = (json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n").encode()
    p = ROOT / name
    if not p.exists():
        with p.open("xb") as f:
            f.write(raw)
    if p.read_bytes() != raw:
        raise ValueError("Existing artifact differs: " + name)
    print(name, len(raw), sha(raw))
    return sha(raw)


def main():
    with ThreadPoolExecutor(2) as pool:
        shard, tokenizer = pool.map(get, (DATA, TOK))
    rows = pq.read_table(pa.BufferReader(shard), columns=["text"]).column(0).to_pylist()
    assert len(rows) == 4358
    tok = Tokenizer.from_str(tokenizer.decode("utf8"))
    groups = defaultdict(list)
    seen, all_articles = set(), set()
    article = None
    for j, raw in enumerate(rows):
        text = raw.strip()
        if not text:
            continue
        if text.startswith("=") and text.endswith("="):
            if re.fullmatch(r"= [^=].* =", text):
                article = priority("article", j)
                all_articles.add(article)
            continue
        if article is None:
            continue
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) < WIDTH or min(ids[:WIDTH]) < 3 or max(ids[:WIDTH]) >= 32000:
            continue
        sample = ids[:WIDTH]
        if tuple(sample) in seen:
            continue
        seen.add(tuple(sample))
        groups[article].append((priority("row", j), j, sample))
    articles = sorted(groups)
    assert len(articles) >= 40
    for bucket in groups.values():
        bucket.sort()
    selected = []
    for k in range(max(map(len, groups.values()))):
        for article in sorted(articles, key=lambda a: priority("round", k, a)):
            if len(groups[article]) > k:
                _, j, ids = groups[article][k]
                selected.append((article,j,ids))
        if len(selected) >= 96:
            break
    selected = selected[:96]
    assert len({x[1] for x in selected}) == 96
    assert len({tuple(x[2][:128]) for x in selected}) == 96
    ids = [x[2] for x in selected]
    groups_out = [articles.index(a) for a, _, _ in selected]
    counts = Counter(groups_out)
    h = write("wiki96.ids.json", {"input_ids":ids, "article":groups_out})
    write("wiki96.lock.json", dict(seed=SEED, data=DATA, tokenizer=TOK, width=WIDTH, n_rows=len(rows),
                                  articles=len(all_articles), eligible=len(seen), article_groups=len(counts),
                                  row_indices=[x[1] for x in selected], selected_groups=groups_out,
                                  sample_sha=h))
    print("source", len(all_articles), "eligible", len(seen), "groups", len(counts),
          "sampled per group", dict(Counter(counts.values())))


if __name__ == "__main__":
    main()
