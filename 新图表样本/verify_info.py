"""Independently check label identity, archive contents and current primary scorer."""
from pathlib import Path
import ast,json,io,zipfile
from unittest.mock import patch
from PIL import Image
import pyarrow.parquet as pq
import prepare_info as prep
import score_info as sc

def bad(f):
    try:f()
    except (ValueError,KeyError):return
    raise AssertionError('malformed input accepted')

def main():
    if not __debug__:raise RuntimeError("Run without -O")
    prep.export()
    sc.export_labels()
    ids=sc.ids();expected=sc.labels()
    assert len(ids)==len(set(ids))==96 and len(set(x['sha'] for x in sc.index()))==48
    chosen={'infovqa:validation:'+k.split(':')[-1]:k for k in ids}
    assert not set(chosen).intersection(prep.meta(l,'id') for l in prep.lines('p2_inputs'))
    loc=[r for r in map(json.loads,prep.lines('locators')) if r['id'] in chosen]
    assert len(loc)==96
    for h,p in prep.source_files().items():
        subset=[r for r in loc if r['source_sha256']==h]
        tree=pq.ParquetFile(p)
        offsets={r['row_in_file']:r['id'] for r in subset}
        start=0
        for k in range(tree.num_row_groups):
            end=start+tree.metadata.row_group(k).num_rows
            positions=sorted(i-start for i in offsets if start<=i<end)
            if positions:
                rows=tree.read_row_group(k,columns=['questionId','answers']).take(positions).to_pylist()
                for i,row in zip(positions,rows):
                    key=chosen[offsets[i+start]]
                    assert key=='info:'+str(row['questionId'])
                    assert expected[key]==row['answers']
            start=end
    with zipfile.ZipFile(sc.ZIP) as z:
        assert not z.comment and z.testzip() is None
        assert all(not x.extra and not x.comment and x.compress_type==0 for x in z.infolist())
        assert set(z.namelist())=={str(i)+'.jpg' for i in range(48)}|{'index.json'}
        for page in sc.index():
            assert set(page)=={'sha','qs','id'} and all(set(q)=={'id','q'} for q in page['qs'])
            b=z.read(page['id']+'.jpg')
            assert sc.H(b)==page['sha']
            with Image.open(io.BytesIO(b)) as image:image.verify()
    path=prep.ROOT/'旧课题再选题/机会验证/score_vision.py'
    raw=path.read_bytes()
    assert sc.H(raw)=='8c6c251d06599026b0cfd8bb230bca055cf4ec8eb87e3f3788790f7da3627443'
    defs=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name in ['canonical','dist','score']]
    src={}
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),src)
    for q,refs in expected.items():
        for ans in [refs[0],refs[-1],refs[0].swapcase(),'  X   y ','3.14','','a','5%']:
            assert src['score'](ans,refs)==(sc.score_id(q,ans),sc.exact_id(q,ans))
    assert sc.score("ab",["ac"])==0 and sc.vendor_rawlen("ab",["ac"])==.5
    mock={q:'placeholder' for q in ids}
    assert sc.evaluate(mock)==sc.evaluate(dict(reversed(list(mock.items()))))
    bad(lambda:sc.evaluate(dict(list(mock.items())[1:])))
    bad(lambda:sc.evaluate({**mock,'extra':'x'}))
    bad(lambda:sc.score('one',[]))
    bad(lambda:sc.score(None,['one']))
    with patch.object(Path,'open',return_value=io.StringIO('{"id":"x","pred":"x"}\n'*2)):
        bad(lambda:sc.load_preds("duplicate"))
    print("PASS: dev-only 48 JPEGs, 96 original label sequences, 768 ANLS/EM controls, 5 negative checks")
if __name__=='__main__':main()
