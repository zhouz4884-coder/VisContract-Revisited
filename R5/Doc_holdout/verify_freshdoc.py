"""CPU recheck from local public material only. Does not read any model outcomes."""
import json,io,ast,csv,zipfile,re
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import prepare_freshdoc as prep
import score_freshdoc as sc
import old_parent_map as old
from fetch_freshdoc import FILE,REV,SIZE,SHA,digest

def reject(f):
    try:f()
    except (ValueError,KeyError):return
    raise RuntimeError("negative test accepted")
def main():
    if not __debug__:raise ValueError("run with assertions enabled")
    prior=json.loads((prep.ROOT/'TrajKV/audit/a2/round7_doc_extra_official_metadata_v1.json').read_bytes())
    assert prior['revision']==REV and any(x['path']=='DocVQA/'+FILE and x["sha256"]==SHA and x["bytes"]==SIZE for x in prior['files'])
    prep.export()
    sc.export_labels()
    cross=old.crosswalk()
    assert old.H(old.enc(cross))=='89e941b2779bbcfc8ca317d5164d59d8551264d0ec36a73f1bc466891bcb4d93'
    parents=cross["qid_to_parent"]
    c={parents[q] for q in cross["cal_qids"]};v={parents[q]for q in cross["val_qids"]}
    keep=[parents[q] for q in cross["keep_val_qids"]]
    assert len(c)==12 and len(v)==26 and len(c&v)==2 and len(cross["drop_val_qids"])==3
    assert len(keep)==len(set(keep))==24 and not c&set(keep)
    previous=set(parents.values())
    metadata=json.loads(sc.LOCK.read_bytes())
    rows=metadata["selected"]
    assert len({r['parent'] for r in rows})==len({r['rgb']for r in rows})==len({r['sha']for r in rows})==96
    assert not previous.intersection(r["parent"] for r in rows)
    # Verify the three-question reverse join again with the public validation parquet's native index.
    import pyarrow.parquet as pq
    valrows=[]
    for f in sorted((prep.TD/'docvqa_validation_pinned').glob("*.parquet")):
        valrows.extend(pq.ParquetFile(f).read(columns=['ucsf_document_id']).column(0).to_pylist())
    assert len(valrows)==5349 and len(set(valrows))==938
    k=0
    for line in old.OLD.open(encoding='utf-8'):
        qid=old.val(line,'sample_id')
        if qid not in parents:continue
        pos=int(re.search(r'docvqa_(\d+)\.jpg$',old.val(line,'image_path')).group(1))
        assert parents[qid]==old.H(valrows[pos]);k+=1
    assert k==177
    registry=prep.source().read(columns=['ucsf_document_id','ucsf_document_page_no','questionId','docId','data_split'])
    use=registry.take([x['row']for x in rows]).to_pylist()
    assert len({x['ucsf_document_id'] for x in use})==96
    assert not set(valrows).intersection(x['ucsf_document_id'] for x in use)
    with zipfile.ZipFile(sc.ZIP)as z:
        assert not z.comment and z.testzip() is None and len(z.infolist())==97
        assert all(not t.extra and not t.comment and t.compress_type==0 for t in z.infolist())
        assert set(z.namelist())=={str(n)+'.jpg' for n in range(96)}|{'index.json'}
        for n,(r,m,x) in enumerate(zip(sc.index(),rows,use)):
            assert set(r)=={'id','sha','qs'} and r['id']==str(n) and len(r['qs'])==1 and set(r['qs'][0])=={'id','q'}
            assert r['qs'][0]['id']=='docfresh:'+x['questionId'] and old.H(x['ucsf_document_id'])==m['parent']
            assert x['data_split']=='train' and x['docId']==m['docId'] and str(x['ucsf_document_page_no'])==m['page']
            raw=z.read(str(n)+'.jpg')
            assert sc.sha(raw)==m["sha"]==r['sha']
            with Image.open(io.BytesIO(raw))as im:
                assert list(im.size)==m["wh"] and sc.sha(im.convert("RGB").tobytes())==m['rgb']
    p=prep.ROOT/'旧课题再选题/机会验证/score_vision.py'
    expected=[f for f in ast.parse(p.read_bytes()).body if isinstance(f,ast.FunctionDef)and f.name in ['canonical','score','dist']]
    ns={};exec(compile(ast.Module(body=expected,type_ignores=[]),str(p),'exec'),ns)
    assert len(sc.labels())==96
    for key,ans in sc.labels().items():
        for s in [ans[0],ans[-1],ans[0].swapcase(),'','a b','  alpha\nBeta ','1.5','XX']:
            assert (sc.score_id(key,s),sc.exact_id(key,s))==ns['score'](s,ans)
    assert sc.score('ab',['ac'])==0 and sc.vendor_rawlen('ab',['ac'])==.5
    preds={q:'control'for q in sc.ids()}
    assert sc.evaluate(preds)==sc.evaluate(dict(reversed(list(preds.items()))))
    reject(lambda:sc.evaluate(dict(list(preds.items())[1:])))
    reject(lambda:sc.evaluate({**preds,'extra':'no'}))
    reject(lambda:sc.score("",[]))
    reject(lambda:sc.score(None,['x']))
    with patch.object(Path,'open',return_value=io.StringIO('{"id":"x","pred":"a"}\n'*2)):
        reject(lambda:sc.load_preds('not_a_file'))
    print('PASS old-page 177/177 parent matches, fresh 96/96, 768 scoring checks, 5 malformed controls')
if __name__=="__main__":main()
