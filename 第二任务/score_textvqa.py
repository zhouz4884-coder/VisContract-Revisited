"""Offline evaluator for TextVQA dev48, deliberately separate from inference ZIP."""
import argparse, hashlib, json, re, statistics, zipfile
from functools import lru_cache
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parents[1]/"baseline_matrix_v3"
archive=here/"textvqa_dev48.zip"
label_path=here/"textvqa_dev48.labels.json"
digest="a7390cef4c681cfeb0e6213834c3b2c25a7d4185fafc6d12c15049d6430caaa0"
def check(cond,msg):
    if not cond: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
@lru_cache(None)
def index():
    check(sha(archive.read_bytes())==digest,"dev archive differs from lock")
    with zipfile.ZipFile(archive) as z:return json.loads(z.read('index.json'))
def dev_ids():return [q["id"] for x in index() for q in x['qs']]
def export_labels():
    # The archive and source lock must already exist. Only parse dev rows.
    dev=json.loads((here/"sources.lock.json").read_text(encoding="utf8"))['dev']
    ids=dev_ids()
    check([sha(x.encode()) for x in ids]==[v for r in dev for v in r["questions"]],"selection mismatch")
    check(len(ids)==len(set(ids))==96,"invalid dev set")
    source=base/"configs/datasets/v3/textvqa_full_refs.jsonl"
    check(sha(source.read_bytes())=="aef61abdd3c73ff548b61a8497fe2497713a92b031dff60e92f5e6461fdaed0c","reference registry changed")
    byid={};codes={q:r['source'] for r in dev for q in r['questions']}
    with source.open("rb") as f:
        for b in f:
            qid=re.search(rb'"id"\s*:\s*"(textvqa:validation:\d+)"',b).group(1).decode()
            if qid not in ids: continue
            a=json.loads(b)
            check(a["id"]==qid and qid not in byid and sha(a["source_cluster_id"].encode())==codes[sha(qid.encode())],"wrong/duplicate reference")
            check(len(a["answers"])==10 and all(isinstance(v,str) for v in a["answers"]),"invalid votes")
            byid[qid]=a['answers']
    check(set(byid)==set(ids),"missing labels")
    encoded=(json.dumps({k:byid[k] for k in ids},ensure_ascii=False,separators=(',',':'))+'\n').encode()
    if label_path.exists():
        check(label_path.read_bytes()==encoded,"existing labels differ")
    else:
        with label_path.open("xb") as f:f.write(encoded)
    print("dev questions",len(byid),"label SHA256",sha(encoded))
@lru_cache(None)
def _evaluator():
    path=base/"code/vendor_textvqa_metric.py"
    code=path.read_bytes()
    check(sha(code)=="b1a8e90abbf35e32e1e6c146c36c4a47ad72b71e73011f97cc3729aa1402b4c5","MMF port has changed")
    ns={"__name__":"_textvqa_locked_mmf"}
    exec(compile(code,str(path),"exec"),ns)
    return ns['TextVQAAccuracyEvaluator']()
def score(prediction,answers):
    """Return MMF ten-annotator soft agreement in [0,1], using the full raw output string."""
    check(isinstance(prediction,str),"prediction must be a raw string")
    check(isinstance(answers,(tuple,list)) and len(answers)==10 and all(isinstance(x,str) for x in answers),"expected 10 string votes")
    return float(_evaluator().eval_pred_list([{'pred_answer':prediction,'gt_answers':list(answers)}]))
@lru_cache(None)
def labels():
    data=label_path.read_bytes()
    check(sha(data)=="e946e0b7af488394719d38dc019fd24e13233a3cf2ba04a05122369474834b9b","unexpected label file")
    x=json.loads(data)
    check(set(x)==set(dev_ids()),"labels differ from dev questions")
    return x
def score_id(question_id,prediction):
    return score(prediction,labels()[question_id])
def evaluate(predictions):
    check(set(predictions)==set(dev_ids()),"unexpected or missing question ids")
    pages={}
    for p in index():
        q1,q2=p['qs']
        pages[p["id"]]=[score_id(q["id"],predictions[q["id"]]) for q in (q1,q2)]
    means=[statistics.mean(pair) for pair in pages.values()]
    return dict(n_images=len(pages),n_questions=len(predictions),mean=statistics.mean(means),
                first=statistics.mean(x[0] for x in pages.values()),second=statistics.mean(x[1] for x in pages.values()),
                both_full_credit=sum(min(x)==1.0 for x in pages.values()),per_image=pages)
def load_preds(path):
    d={}
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip(): continue
            x=json.loads(line);k=x['id']
            check(k not in d,"duplicate prediction id "+k)
            d[k]=x['pred']
    return d
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--labels",action="store_true")
    p.add_argument("--pred",type=Path,help="JSONL, one {id: question_id, pred: raw_string} per question")
    a=p.parse_args()
    if a.labels: export_labels()
    if a.pred:print(json.dumps(evaluate(load_preds(a.pred)),ensure_ascii=False))
    if not a.labels and not a.pred:p.error("use --labels or --pred PATH")
