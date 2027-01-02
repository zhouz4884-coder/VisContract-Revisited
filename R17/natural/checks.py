"""Strict training question screen and authored, parameterized SQL checks."""

from sources import LOCAL
from contextlib import closing
from collections import Counter
import json, sqlite3, re


def dbopen(db):
    p = (LOCAL / (db + ".sqlite")).resolve()
    assert p.parent == LOCAL.resolve()
    c = sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True)
    if hasattr(sqlite3, "SQLITE_DBCONFIG_DQS_DML"):
        c.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
    c.execute("PRAGMA trusted_schema=OFF")
    c.execute("PRAGMA query_only=ON")
    c.text_factory = lambda b: b.decode("utf8", "replace")
    return closing(c)


def q(name):
    return '"' + name.replace('"', '""') + '"'


def schema(c):
    tables = [
        t
        for t, in c.execute(
            "select name from sqlite_master where type='table' and name not like 'sqlite_%' and upper(sql) not like '%VIRTUAL TABLE%'"
        )
    ]
    cols = {
        t: [i[1] for i in c.execute("select * from pragma_table_info(?)", (t,))]
        for t in tables
    }
    links = set()
    for t in tables:
        fks = c.execute("select * from pragma_foreign_key_list(?)", (t,)).fetchall()
        for sid, seq, other, l, r, *_ in fks:
            if sum(i[0] == sid for i in fks) != 1 or not r:
                continue
            a = tuple(s.lower() for s in (t, l, other, r))
            links.update([a, a[2:] + a[:2]])
    return cols, links


word = r"[A-Za-z_]\w*"
PAT = re.compile(
    rf"""\s*SELECT\s+(?:DISTINCT\s+)?({word})\.({word})
\s+FROM\s+({word})\s+(?:AS\s+)?({word})
\s+(?:INNER\s+)?JOIN\s+({word})\s+(?:AS\s+)?({word})
\s+ON\s+({word})\.({word})\s*=\s*({word})\.({word})
\s+WHERE\s+({word})\.({word})\s*=\s*('[^']*'|"[^"]*"|-?\d+(?:\.\d+)?)\s*;?\s*""".replace(
        "\n", ""
    ),
    re.I | re.ASCII,
)


def match(s):
    m = PAT.fullmatch(s)
    if not m:
        return
    va, v, t1, a1, t2, a2, la, l, ra, r, ea, e = (x.lower() for x in m.groups()[:-1])
    t = {a1: t1, a2: t2}
    if len(t) != 2 or t1 == t2 or set(t) != {la, ra} or set(t) != {va, ea}:
        return
    key = {la: l, ra: r}
    val = m.groups()[-1]
    val = (
        val[1:-1] if val[0] in ["'", '"'] else (float(val) if "." in val else int(val))
    )
    if key[ea] == e or key[va] == v:
        return
    return (t[ea], e, key[ea], t[va], key[va], v), val


def align(cols, spec):
    l, e, b, r, k, v = spec

    def get(items, name):
        return next(i for i in items if i.lower() == name.lower())

    l, r = get(cols, l), get(cols, r)
    return l, get(cols[l], e), get(cols[l], b), r, get(cols[r], k), get(cols[r], v)


def sql(spec):
    l, e, b, r, k, v = map(q, spec)
    return (
        f"SELECT a.{e}, a.{b}, z.{k}, z.{v} FROM {l} a JOIN {r} z ON a.{b}=z.{k} WHERE a.{e}=?",
        f"SELECT {b} FROM {l} WHERE {e}=?",
        f"SELECT {v} FROM {r} WHERE {k}=?",
    )


def unique(c, spec, val):
    jt, lt, rt = sql(spec)
    a = c.execute(lt, (val,)).fetchmany(2)
    if len(a) != 1 or a[0][0] is None:
        return
    b = c.execute(rt, (a[0][0],)).fetchmany(2)
    if len(b) != 1 or b[0][0] is None:
        return
    rows = c.execute(jt, (val,)).fetchmany(2)
    if len(rows) != 1:
        return
    e, k, h, v = rows[0]
    if str(k) == str(h) and (k,) == a[0] and (v,) == b[0]:
        return e, k, v


def usable(x):
    if isinstance(x, bytes) or x is None or str(x).strip() != str(x):
        return False
    s = str(x)
    return (
        s.isascii()
        and s.isprintable()
        and len(s) > 0
        and s.lower()
        not in ["n/a", "none", "null", "unknown", "nan", "?", "-", "na", "undefined"]
        and not ("|" in s or "@" in s or "://" in s or "  " in s)
    )


def safe(row):
    e, k, v = map(str, row)
    return (
        all(usable(x) for x in row)
        and len(e) <= 48
        and len(k) <= 18
        and len(v) <= 28
        and len(set(x.lower() for x in [e, k, v])) == 3
    )


def pool(c, spec):
    l, e, b, r, k, v = map(q, spec)
    # Count every source row, including links to NULL and unmatched rows.
    stmt = f"""WITH a AS (SELECT {e} ent,{b} lk FROM {l} GROUP BY {e} HAVING count(*)=1),
             z AS (SELECT {k} rk,{v} ans FROM {r} GROUP BY {k} HAVING count(*)=1)
             SELECT ent,lk,rk,ans FROM a JOIN z ON a.lk=z.rk"""
    return sorted(
        [
            (e, k, v)
            for e, k, h, v in c.execute(stmt)
            if str(k) == str(h) and safe((e, k, v))
        ],
        key=lambda row: tuple(map(str, row)),
    )


def sample(rows, n=6):
    seen = set()
    out = []
    for row in rows:
        tags = {str(x).lower() for x in row}
        if tags & seen:
            continue
        seen.update(tags)
        out.append(row)
        if len(out) == n:
            break
    return out


def training(name):
    return json.loads((LOCAL / (name + ".json")).read_text(encoding="utf8"))


def screen(name):
    entries = training(name)
    ct = Counter()
    selected = []
    for i, item in enumerate(entries):
        db = item["db_id"]
        s = item.get("query", item.get("SQL"))
        ct["total"] += 1
        if not re.search(r"\bjoin\b", s, re.I):
            continue
        ct["join_keyword"] += 1
        p = match(s)
        if not p:
            continue
        ct["strict_shape"] += 1
        if name != "Spider":
            continue
        spec, value = p
        with dbopen(db) as c:
            cols, fks = schema(c)
            try:
                spec = align(cols, spec)
            except StopIteration:
                continue
            l, e, b, r, k, v = spec
            if tuple(x.lower() for x in [l, b, r, k]) not in fks:
                continue
            ct["declared_single_fk"] += 1
            row = unique(c, spec, value)
            if row is None:
                continue
            ct["one_exact_link_and_answer"] += 1
            if not safe(row):
                continue
            ct["short_ascii_clean"] += 1
            rows = pool(c, spec)
            if row not in rows or len(sample([row] + rows)) < 6:
                continue
            ct["one_anchor_plus_five"] += 1
            selected.append((i, db, spec, row))
    if name == "Spider":
        ct["compatible_databases"] = len({d for i, d, s, r in selected})
        ct["compatible_schemas"] = len({(d, s) for i, d, s, r in selected})
        ct["compatible_distinct_facts"] = len({(d, s, r) for i, d, s, r in selected})
    return dict(ct), selected


if __name__ == "__main__":
    for name in ["BIRD", "Spider"]:
        ct, sel = screen(name)
        print(name, ct)
        print(Counter((d, s) for i, d, s, r in sel))
