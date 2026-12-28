"""Append content IDs for label-free transfer sets, atomically and without rewriting previous receipts."""
from pathlib import Path
from receipt8 import run,sha
import json,sys
def capture(dst,stage):
    scratch='before_extensions_'+stage+'.json'
    run(scratch)
    obj=json.loads(Path(scratch).read_bytes())
    for s in ('ocr','gqa','viz'):
        for suffix in ('*.zip','*.json'):
            for p in Path('.').glob(s+suffix):obj['data'][p.name]=sha(p)
    obj['extra_checks']={}
    for fn in Path('TinyWrite').glob('p*/*.bin'):
        obj['extra_checks'][fn.as_posix()]=dict(sha=sha(fn),bytes=fn.stat().st_size)
    obj['extrasource']=sha(scratch)
    with Path(dst).open('x')as fp:json.dump(obj,fp,indent=1,ensure_ascii=False)
    print(dst,sha(dst),len(obj['extra_checks']))
if __name__=='__main__':capture(*sys.argv[1:])