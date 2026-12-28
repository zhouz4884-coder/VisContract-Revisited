"""End-to-end CPU-only audit of the two locked exports, never loading experiment outputs."""
import ast,io,json,zipfile
from unittest.mock import patch
from pathlib import Path
from collections import Counter
from PIL import Image
import prepare_docs as prep
import score_docnew as score

def extract(path,names):
    body=[n for n in ast.parse(path.read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert set(names)=={n.name for n in body}
    ns={};exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),ns)
    return ns
def reject(fn):
    try:fn()
    except (ValueError,KeyError):return
    raise AssertionError("negative control failed")
def main():
    if not __debug__:raise RuntimeError("Do not use -O")
    frozen=prep.freeze()
    assert frozen==prep.load_lock()
    source=prep.ROOT/"旧课题再选题/机会验证/score_vision.py"
    legacy=extract(source,['canonical','dist','score'])
    other=extract(prep.ROOT/'baseline_matrix_v3/code/metrics.py',['normalize_anls','levenshtein','anls_vendor_rawlen'])
    print('scoring sources',prep.H(source.read_bytes()),prep.H((prep.ROOT/'baseline_matrix_v3/code/metrics.py').read_bytes()))
    seen=set()
    for split in ['dev32','confirm72']:
        prep.export(split)
        score.export_labels(split)
        im=score.index(split);qids=score.ids(split)
        refs=score.labels(split)
        assert len(qids)==len(set(qids))==len(refs)==2*len(im)
        assert not set(qids)&seen
        seen.update(qids)
        with zipfile.ZipFile(prep.HERE/f'docnew_{split}.zip') as z:
            assert not z.comment and z.testzip() is None and len(z.infolist())==len(im)+1
            assert all(x.compress_type==0 and not x.comment and not x.extra for x in z.infolist())
            assert set(z.namelist())=={str(i)+'.jpg' for i in range(len(im))}|{'index.json'}
            for j,x in enumerate(im):
                assert x['id']==str(j) and set(x)=={'id','sha','qs'}
                assert len(x['qs'])==2 and all(set(q)=={'id','q'} and q['id'].startswith('docnew:') for q in x['qs'])
                raw=z.read(f"{j}.jpg")
                assert score.digest(raw)==x['sha']==frozen[split][j]['image']
                with Image.open(io.BytesIO(raw)) as f:
                    assert list(f.size)==frozen[split][j]['wh'] and f.format=='PNG'
                    assert min(f.size)>=1024 and f.width*f.height>=2_000_000
                    assert prep.H(f.convert('RGB').tobytes())==frozen[split][j]['rgb']
        checks=0
        for qid,ans in refs.items():
            for test in [ans[0],ans[-1],ans[0].swapcase(),' A  cat ','','1,234','Aß','3.14']:
                vals=legacy['score'](test,ans)
                assert vals==(score.score_id(qid,test),score.exact_id(qid,test))
                assert abs(other['anls_vendor_rawlen'](test,ans)-score.vendor_rawlen(test,ans))<1e-12
                checks+=1
        controls={k:'control' for k in qids}
        assert score.evaluate(controls)==score.evaluate(dict(reversed(list(controls.items()))),split)
        reject(lambda:score.evaluate(dict(list(controls.items())[1:])))
        reject(lambda:score.evaluate({**controls,'unknown':'text'}))
        reject(lambda:score.evaluate(controls,'confirm72' if split=='dev32' else 'dev32'))
        with patch.object(Path,'open',return_value=io.StringIO('{"id":"x","pred":"a"}\n'*2)):reject(lambda:score.load_preds("no_file"))
        print(split,checks,'ANLS/EM and alternative scoring matches')
    assert len(seen)==208
    assert score.score('ab',['ac'])==0 and score.vendor_rawlen('ab',['ac'])==.5
    reject(lambda:score.evaluate({i:'x' for i in seen}))
    reject(lambda:score.score('foo',[]))
    reject(lambda:score.score(None,['a']))
    print('PASS: 104 document-disjoint pages, 208 questions, 1664 scoring controls per metric, 11 rejected malformed cases')
if __name__=="__main__":main()
