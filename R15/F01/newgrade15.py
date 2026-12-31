"""TAT-DQA 96 paired extraction subset. Controlled offline scoring only.
Inputs are decoded texts, never full trace objects. Uses project ANLS; not
official TAT-DQA numerical evaluation. No calls to the historical row unlocker.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import importlib.util

def _trusted_common():
    f = Path(__file__).resolve().with_name('grade15.py')
    raw = f.read_bytes()
    if f.is_symlink() or hashlib.sha256(raw).hexdigest() != '87d1e4dc9a25468f60d7f1bd13cacee9aeef6d6c349917e0a92fdc6488ed9cc3':
        raise ValueError('legacy scoring wrapper version')
    spec = importlib.util.spec_from_file_location('_r15_metric_adapter', f)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(raw,str(f),'exec'),mod.__dict__)
    return mod

common = _trusted_common()

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = 'new15_hd_manifest.json'
MHASH = '052110e79db1ce4fdee645db19f10714c280489e2d19b6721959b7f9efc225ee'
LOCK = 'new15_hd.lock.json'
LHASH = 'b3e752e64317f42a54038f328526a7bd0ebeea844fc6fda018e3f0a7972a07a8'
GOLD = 'gold_hd.json'


def _read(f,h):
    common._require(f.is_file() and not f.is_symlink() and f.resolve(strict=True)==f, 'bad source path')
    b=f.read_bytes()
    common._require(hashlib.sha256(b).hexdigest()==h,'binding mismatch')
    return json.loads(b)


def _check(ok):
    common._require(ok,'inconsistent new-development score packet')


@lru_cache(maxsize=1)
def _context():
    _check(__debug__)
    _read(HERE/LOCK,LHASH)
    m=_read(HERE/MANIFEST,MHASH)
    _check(m['n']==len(m['rows'])==96 and m['lock']==LHASH)
    p=_read(ROOT/'_new'/GOLD,m['gold'])
    _check(len(p)==len({r['source']for r in p})==len({r['sha']for r in p})==len({r['uid']for r in p})==96)
    _check(len({id for r in p for id in r['ids']})==192)
    for j,(a,b) in enumerate(zip(m['rows'],p,strict=True)):
        _check(a['j']==j and all(a[k]==b[k]for k in ('j','source','sha','packet')))
        _check(len(b['labels'])==len(b['ids'])==2)
        _check(all(len(t)==1 and isinstance(t[0],str) and t[0].strip() for t in b['labels']))
    # Compile frozen metric code only. No legacy data or permit is opened.
    impl=common._module('metric12',common._METRIC)
    official=impl.original()
    _check(all(official(t[0],t)==1. for b in p for t in b['labels']))
    return official,impl.soft,[b['labels']for b in p]


def init():
    _context()
    return dict(phase='new-2019-report-train',parents=96,turns=192,manifest=MHASH,lock=LHASH)


def grade(j,answer1: str,answer2: str):
    common._require(type(j)is int and 0<=j<96,'new-development index')
    common._require(isinstance(answer1,str) and isinstance(answer2,str),'two decoded strings required')
    exact,soft,refs=_context()
    return common._score((answer1,answer2),refs[j],exact,soft)
