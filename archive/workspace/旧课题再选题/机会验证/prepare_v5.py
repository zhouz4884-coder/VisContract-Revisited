"""Create an answer-free list of fresh target questions on previously seen pages."""
from prepare_v2 import chosen,entries
from pathlib import Path
import json,hashlib,sys
def items():
    d={x['sample_id']:x for x in entries('validation')}
    for x in (0,32):
        for p,q in chosen(x):
            row=[d[q['sample_id'][:-1]+j] for j in ('1','3')]
            assert all(r['image_sha256']==q['image_sha256'] for r in row)
            yield q['sample_id'],row
if __name__=='__main__':
    md={k:[dict(id=r['sample_id'],q=r['question'],sha=r['image_sha256']) for r in v] for k,v in items()}
    assert len(md)==59
    b=(json.dumps(md,ensure_ascii=False)+'\n').encode('utf8')
    with Path(sys.argv[1]).open('xb') as f:f.write(b)
    print(len(md),len(b),hashlib.sha256(b).hexdigest())
