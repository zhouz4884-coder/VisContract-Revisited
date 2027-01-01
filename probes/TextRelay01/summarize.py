"""Make the shareable numerical summary from three local raw outputs. Standard library."""
import sys,json,hashlib
from pathlib import Path

def build(relay,ref,order):
    root=Path(__file__).resolve().parent
    assert __debug__
    names=['relay.py','reference64.py','order.py']
    for name,digest in zip(names,[relay['code_sha256'],ref['sha256'],order['sha256']]):
        assert hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest or hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    totals={}
    for mode in ['paired','centered','holdout','centered_holdout']:
        for same in ([True,False] if mode in ['paired','centered'] else [False]):
            group=[v for k,v in order[mode].items() if ('-'in k and k[:4]==k[5:])==same]
            assert len(group)==(4 if same or 'holdout'in mode else 12)
            totals[mode+('_same'if same else '_different')]=dict(
                by_key=sum(r['by_key'][0]for r in group),by_row=sum(r['by_row'][0]for r in group),
                total=sum(r['by_key'][1]for r in group),key_whole=sum(r['key_whole']for r in group),
                row_whole=sum(r['row_whole']for r in group))
    main=relay['runs']['open']['records'][0]
    assert ref['unmasked_argmax']==main['raw_ids']
    gap=max(abs(x-y)for row1,row2 in zip(ref['unmasked_digit_logits'],main['digit_scores'])for x,y in zip(row1,row2))
    assert gap<.002 and ref['duplicate_gap']==0
    for key,r in relay['runs'].items():
        assert len(r['records'])==24
        for k,field in [('first_token','free'),('choice','forced_set'),('format','in_four')]:
            assert r[k]==[sum(sum(row[field]) for row in r['records']),sum(all(row[field]) for row in r['records'])]
    return dict(meta={k:relay[k]for k in ['model','python','torch','transformers','tokenizers','threads','spans','Q','code_sha256']},
                raw_omitted=True,check_digit_max_abs_gap=gap,control_native_max_abs_gap=relay['native_gap'],
                max_deltas=relay['max_deltas'],fp32=relay['structure'],
                fp64={k:ref[k]for k in ['sha256','duplicate_gap','cases']},
                responses={k:{f:r[f]for f in ['first_token','choice','format','distinct_raw_tuples']} for k,r in relay['runs'].items()},
                probe=relay['lookup'],order_totals=totals,order_check=order)

if __name__=='__main__':
    assert len(sys.argv)==4
    print(json.dumps(build(*(json.loads(Path(f).read_text(encoding='utf-8-sig'))for f in sys.argv[1:])),indent=2,allow_nan=False))
