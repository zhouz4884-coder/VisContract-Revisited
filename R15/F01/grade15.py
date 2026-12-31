"""R15 legacy DEV48 offline scoring. No data access on import.
Use only on the licensed score host. Arguments are the two decoded answer
strings for the same permitted document and a zero-based DEV48 index.
This is not an entry point for any new sample population.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import importlib.util

BASE = Path(__file__).resolve().parents[2]
D = BASE / 'R12' / 'F01'
_GUARD = '73474dd7df5fa8c46611c5d8faa8862ddaa761261ee0632104a886166786b4ad'
_METRIC = '35810e30de3837c801016f71409e09d2a37cfe9de4d76749a226ccf6764cd3b2'
_ALLOW = '4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
_P0 = 'aabd66628502a0559e3dcf9eac127035961da5b5630f83cdc87af7aa6886db14'


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _module(name, expected):
    f = D / (name + '.py')
    _require(f.resolve(strict=True) == f and f.is_file() and not f.is_symlink(), 'redirected source')
    raw = f.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected, 'legacy code version')
    spec = importlib.util.spec_from_file_location('_offline_' + name, f)
    m = importlib.util.module_from_spec(spec)
    # Execute the validated bytes, without importing helpers from a user-modifiable path.
    exec(compile(raw, str(f), 'exec'), m.__dict__)
    return m


def _score(answers, refs, metric, soft):
    exact, smooth = [], []
    for answer, labels in zip(answers, refs, strict=True):
        x = metric(answer, labels)
        y = soft(answer, labels)
        _require(0 <= y <= 1 and x == (y if y > 0.5 else 0.), 'cross-implementation mismatch')
        exact.append(x * 100.0)
        smooth.append(y * 100.0)
    return dict(first=exact[0], second=exact[1], U=min(exact),
                soft1=smooth[0], soft2=smooth[1], soft=min(smooth))


@lru_cache(maxsize=1)
def _context():
    _require(__debug__, 'run without -O')
    guard = _module('guard12', _GUARD)
    m = _module('metric12', _METRIC)
    allow, questions, offsets = m.permit(_P0, 'P0')
    _require(guard.W_HASH == _ALLOW == m.ALLOW and guard.W == allow, 'permit mismatch')
    _require(len({r['parent'] for r in allow['dev']}) == 48, 'DEV48 parent identity')
    _require(len({r['src'] for r in allow['dev']}) == 48, 'DEV48 page identity')
    target = m.plan(allow, questions, offsets)
    _require(len(target) == 96, 'old paired entries only')
    for j in range(48):
        _require(guard.legal('E', j, False) == allow['dev'][j], 'old order')
    metric = m.original()
    selected = m.read_rows()
    import pyarrow.parquet as pq
    shard = m.strict(BASE / 'R7' / 'Doc_new' / 'train-00003-of-00012.parquet')
    with pq.ParquetFile(shard) as pf:
        refs = m.answers(pf, target, selected, metric)
    return guard, metric, m.soft, refs


def init():
    """Optional eager validation and one-time loading. Returns non-sensitive counts only."""
    _context()
    return dict(phase='old-DEV48', parents=48, turns=96, source=_P0, allow=_ALLOW)


def grade(j, answer1: str, answer2: str):
    """Score a single pair on a 0..100 scale. Caller checks token traces and decoding."""
    _require(type(j) is int and 0 <= j < 48, 'only legacy DEV48')
    _require(isinstance(answer1, str) and isinstance(answer2, str), 'two strings required')
    guard, metric, soft, refs = _context()
    _require(guard.legal('E', j, False)['j'] == j, 'legacy document mismatch')
    return _score((answer1, answer2), refs[j], metric, soft)
