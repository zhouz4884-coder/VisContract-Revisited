"""Recheck original source membership, ZIP and MMF metric. No actual model outputs."""
import ast,io,json,re,zipfile
from unittest.mock import patch
from PIL import Image
import prepare_confirm96 as p
import score_confirm96 as s

def rejected(action):
    try: action()
    except (ValueError,KeyError):return
    raise AssertionError("negative case not rejected")

def main():
    if not __debug__:raise RuntimeError("Do not disable assertions")
    p.export()
    s.export_labels()
    locked=p.load_lock()
    ids=s.ids()
    assert len(ids)==len(set(ids))==192
    assert not set(s.sha(i) for i in ids).intersection(q for row in locked['dev'] for q in row['questions'])
    assert s.sha((p.HERE/"textvqa_dev48.labels.json").read_bytes())=="e946e0b7af488394719d38dc019fd24e13233a3cf2ba04a05122369474834b9b"
    base=p.HERE.parents[1]/'baseline_matrix_v3'
    locators=base/'configs/datasets/v3/textvqa_locators.jsonl'
    refs={line["id"]:line["image_sha256"] for line in (json.loads(v) for v in locators.open(encoding="utf8")) if line["id"] in ids}
    assert set(refs)==set(ids) and len(set(refs.values()))==96
    with zipfile.ZipFile(s.ZIP) as z:
        assert not z.comment and z.testzip() is None and len(z.infolist())==97
        assert set(z.namelist())=={'index.json'}|{str(i)+'.jpg' for i in range(96)}
        assert all(e.compress_type==zipfile.ZIP_STORED and not e.comment and not e.extra for e in z.infolist())
        for i,page in enumerate(s.index()):
            assert page["id"]==str(i) and set(page)=={'id','sha','qs'} and len(page["qs"])==2
            data=z.read(page["id"]+".jpg")
            assert s.sha(data)==page['sha']==locked["reserve"][i]["image"]
            assert all(set(q)=={'id','q'} and refs[q["id"]]==page['sha'] for q in page['qs'])
            with Image.open(io.BytesIO(data)) as img:img.verify()
    manifest=json.loads((base/'audit/upstream/metrics_source_lock_v1.json').read_text(encoding='utf8'))
    ns={"re":re}
    for name,klass in [('mmf_processors.py','EvalAIAnswerProcessor'),('mmf_m4c_evaluators.py','TextVQAAccuracyEvaluator')]:
        rec=next(r for r in manifest['sources'] if r['local_path'].endswith('/'+name))
        path=base/rec['local_path']
        assert s.sha(path.read_bytes())==rec['sha256'] and rec['commit']=='72f898ec35af86567423c7a019dd1dc5175d1a5a'
        body=next(n for n in ast.parse(path.read_text(encoding='utf8')).body if isinstance(n,ast.ClassDef) and n.name==klass)
        body.bases=[];body.decorator_list=[]
        exec(compile(ast.Module(body=[body],type_ignores=[]),str(path),'exec'),ns)
    evaluator=ns['TextVQAAccuracyEvaluator']()
    for count in range(11):
        assert abs(s.score("the ONE!",['1']*count+['2']*(10-count))-min(1,count*.3))<1e-12
    for qid,votes in s.labels().items():
        assert len(votes)==10
        for pred in [votes[0],votes[-1],"a cat!","3.14","two","hi, WORLD","", "can't"]:
            ref=evaluator.eval_pred_list([{'pred_answer':pred,'gt_answers':votes}])
            assert abs(s.score_id(qid,pred)-ref)<1e-12
    control={i:"control" for i in ids}
    agg=s.evaluate(control)
    assert agg==s.evaluate(dict(reversed(list(control.items()))))
    assert (agg['n_images'],agg['n_questions'])==(96,192) and len(agg['per_image'])==96
    rejected(lambda:s.evaluate(dict(list(control.items())[1:])))
    rejected(lambda:s.evaluate({**control,"wrong":"x"}))
    rejected(lambda:s.score("one",["one"]*9))
    rejected(lambda:s.score(None,["one"]*10))
    with patch.object(s.Path,"open",return_value=io.StringIO('{"id":"x","pred":"b"}\n'*2)):
        rejected(lambda:s.load_preds("duplicate.jsonl"))
    with patch.object(s.Path,"read_bytes",return_value=b'{}'):
        s.labels.cache_clear()
        rejected(s.labels)
        s.index.cache_clear()
        rejected(s.index)
    print('PASS: 96 images / 192 distinct IDs / 1536 MMF checks / 11 vote checks / 7 negative checks')
if __name__=="__main__":main()
