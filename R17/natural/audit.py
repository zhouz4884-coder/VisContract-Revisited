"""Independent data-only verification of displayed rows and nominal permutation targets."""

from collections import Counter, defaultdict
from contextlib import closing
from itertools import permutations, product
import json, sqlite3
from sources import HERE, LOCAL, sha


def quote(x):
    return '"' + x.replace('"', '""') + '"'


def audit():
    expected = json.loads((HERE / "coverage.json").read_text("utf-8"))["constructed"]
    manifest = json.loads((HERE / "source_manifest.json").read_text("utf-8"))["Spider"]
    data = (LOCAL / "panels.jsonl").read_bytes()
    assert sha(data) == expected["panels_sha256"]
    assert sha((LOCAL / "Spider.json").read_bytes()) == manifest["train_sha256"]
    originals = json.loads((LOCAL / "Spider.json").read_text("utf-8"))
    blocks = [json.loads(s) for s in data.splitlines()]
    traces = json.loads((LOCAL / "sql_evidence.json").read_text("utf-8"))
    assert len(traces) == len(blocks) == 48
    assert len({p["id"] for p in blocks}) == 48
    rowids = defaultdict(set)
    seen_db = set()
    n = Counter()
    for p, t in zip(blocks, traces, strict=True):
        assert p["id"] == t["id"]
        db = p["db"]
        file = LOCAL / (db + ".sqlite")
        if db not in seen_db:
            assert sha(file.read_bytes()) == manifest["sqlite_sha256"][db]
            seen_db.add(db)
        if "orig_question" in p:
            item = originals[t["original_train_row"]]
            assert item["db_id"] == db and item["question"] == p["orig_question"]
            assert 0 <= p["orig_index"] < 3
            assert p["entities"][p["orig_index"]].lower() in item["question"].lower()
            n["original_anchors"] += 1
        else:
            assert t["original_train_row"] is None and "orig_index" not in p
        l, e, b, r, k, v = map(quote, t["schema"])
        with closing(
            sqlite3.connect(file.as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as c:
            c.execute("PRAGMA query_only=ON")
            c.execute("PRAGMA trusted_schema=OFF")
            for tab, column, key, vals, keys in [
                (l, e, b, p["entities"], p["links"]),
                (r, k, v, p["links"], p["values"]),
            ]:
                # Scan for all records matching the printed field, even if a JOIN would hide them.
                query = f"SELECT x.rowid, CAST(x.{column} AS TEXT), CAST(x.{key} AS TEXT) FROM {tab} AS x WHERE CAST(x.{column} AS TEXT)=?"
                for entity, answer in zip(vals, keys, strict=True):
                    rec = c.execute(query, (entity,)).fetchall()
                    assert len(rec) == 1 and rec[0][1:] == (entity, answer)
                    rowid = rec[0][0]
                    assert rowid not in rowids[db, tab]
                    rowids[db, tab].add(rowid)
                    n["source_rows"] += 1
            query = f"SELECT CAST(z.{v} AS TEXT) FROM {r} z INNER JOIN {l} a ON z.{k}=a.{b} WHERE a.{e}=?"
            for entity, answer in zip(p["entities"], p["values"], strict=True):
                assert c.execute(query, (entity,)).fetchall() == [(answer,)]
                n["reverse_join_checks"] += 1
        records = list(zip(p["entities"], p["links"], strict=True))
        answers = dict(zip(p["links"], p["values"], strict=True))
        golden = dict(zip(p["entities"], p["values"], strict=True))
        assert (
            len(records)
            == len(answers)
            == len(golden)
            == len(set(golden.values()))
            == 6
        )
        assert (
            len({s.casefold() for s in p["entities"] + p["links"] + p["values"]}) == 18
        )
        score = Counter()
        for a, b in product(permutations(records[:3]), permutations(records[3:])):
            read = list(a) + records[3:]
            write = list(b) + records[:3]
            assert all(
                {e: answers[k] for e, k in doc} == golden for doc in [read, write]
            )
            for e in p["entities"][:3]:
                pos = [who for who, k in read].index(e)
                competitor = answers[write[pos][1]]
                assert competitor != golden[e] and competitor == golden[write[pos][0]]
                score[e, competitor] += 1
                n["nominal_predictions"] += 1
        assert len(score) == 9 and set(score.values()) == {12}
        n["parents"] += 1
    assert n == Counter(
        parents=48,
        source_rows=576,
        reverse_join_checks=288,
        original_anchors=8,
        nominal_predictions=5184,
    )
    print(json.dumps(dict(n), indent=2, sort_keys=True))


if __name__ == "__main__":
    audit()
