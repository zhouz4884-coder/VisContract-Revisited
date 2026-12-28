"""Local control tests; reads no reserved questions/answers or model predictions."""
import ast, json, re, hashlib, random, zipfile, io
from unittest.mock import patch
from PIL import Image
import prepare as p
import score_textvqa as s

def check_no(fn):
    try:fn()
    except (KeyError, ValueError):return
    raise AssertionError("bad input accepted")

def main():
    if not __debug__:raise RuntimeError("Please omit -O")
    p.export_dev(p.sources())
    s.export_labels()
    z=json.loads((s.here/'sources.lock.json').read_text(encoding='utf8'))
    assert len(z['dev'])==48 and len(z['reserve'])==96
    for k in ['source','image']:
        assert len({a[k] for a in z['dev']+z['reserve']})==144
    assert len({q for r in z['dev']+z['reserve'] for q in r['questions']})==288
    assert s.sha((s.here/'sources.lock.json').read_bytes())=='e1978311fd5fad6eb5c3b7d50b1cfbeab85c06f05c782b902a33085b92ab06f9'
    answers=s.labels()
    assert len(answers)==96 and all(len(v)==10 for v in answers.values())
    with zipfile.ZipFile(s.archive) as f:
        assert all(a.compress_type==zipfile.ZIP_STORED for a in f.infolist())
        assert set(f.namelist())=={'index.json'}|{f'{i}.jpg' for i in range(48)}
        assert f.testzip() is None
        for i,a in enumerate(json.loads(f.read('index.json'))):
            assert a['id']==str(i) and set(a)=={'id','sha','qs'}
            assert [s.sha(q['id'].encode()) for q in a['qs']]==z['dev'][i]['questions']
            assert all(set(q)=={'id','q'} and q['id'] in answers for q in a['qs'])
            raw=f.read(a['id']+'.jpg')
            assert s.sha(raw)==a["sha"]==z['dev'][i]['image']
            with Image.open(io.BytesIO(raw)) as im:im.verify()
    upstream=json.loads((s.base/'audit/upstream/metrics_source_lock_v1.json').read_text(encoding='utf8'))
    ns={"re":re}
    for name,klass in [('mmf_processors.py','EvalAIAnswerProcessor'),('mmf_m4c_evaluators.py','TextVQAAccuracyEvaluator')]:
        rec=next(r for r in upstream['sources'] if r['local_path'].endswith('/'+name))
        path=s.base/rec['local_path']
        assert s.sha(path.read_bytes())==rec['sha256'] and rec['commit']=='72f898ec35af86567423c7a019dd1dc5175d1a5a'
        body=next(n for n in ast.parse(path.read_text(encoding='utf8')).body if isinstance(n,ast.ClassDef) and n.name==klass)
        body.bases=[];body.decorator_list=[]
        exec(compile(ast.Module(body=[body],type_ignores=[]),str(path),'exec'),ns)
    ev=ns['TextVQAAccuracyEvaluator']()
    for k in range(11):
        v=['yes']*k+['other']*(10-k)
        assert abs(s.score("YES!",v)-min(1,k*.3))<1e-10
    cases=0
    for qid,v in answers.items():
        for pred in [v[0],v[-1],"THE two!", "3.14", "can't", "foo, BAR","", "a\nred"]:
            ref=ev.eval_pred_list([{"pred_answer":pred,"gt_answers":v}])
            assert abs(s.score_id(qid,pred)-ref)<1e-12
            cases+=1
    pred={q:"control" for q in s.dev_ids()}
    a=s.evaluate(pred)
    assert a==s.evaluate(dict(reversed(list(pred.items()))))
    check_no(lambda:s.evaluate(dict(list(pred.items())[1:])))
    check_no(lambda:s.evaluate({**pred,"invalid":"x"}))
    check_no(lambda:s.score('a',['b']*9))
    check_no(lambda:s.score(None,['b']*10))
    with patch.object(s.Path,'open',return_value=io.StringIO('{"id":"x","pred":"a"}\n'*2)):
        check_no(lambda:s.load_preds("duplicate.jsonl"))
    s.labels.cache_clear()
    with patch.object(s.Path,'read_bytes',return_value=b"{}"):check_no(s.labels)
    print("PASS: 48 public images, 96 dev questions, 96 reserve hashes, MMF comparisons",cases,"vote checks 11, rejection checks 6")

if __name__=="__main__":main()
