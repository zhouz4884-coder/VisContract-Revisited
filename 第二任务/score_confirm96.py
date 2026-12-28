"""Local TextVQA confirm96 labels and evaluation. The dev48 module remains untouched."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,re,statistics,zipfile
from functools import lru_cache
HERE=Path(__file__).resolve().parent
ZIP=HERE/"textvqa_confirm96.zip"
LABELS=HERE/"textvqa_confirm96.labels.json"
LOCK_SHA="e1978311fd5fad6eb5c3b7d50b1cfbeab85c06f05c782b902a33085b92ab06f9"
ARCHIVE_SHA="9d72f7e87dba2b1a878d09a158ee7c57fbe0f0ef10db03664ec6dd54269ca769"
REG_SHA="aef61abdd3c73ff548b61a8497fe2497713a92b031dff60e92f5e6461fdaed0c"
LABEL_SHA="1f2af152c9bbbd7c4424fbf0e6476ba89c91a59ae38663f8dd4e68dc0621747b"

def sha(x):return hashlib.sha256(x.encode() if isinstance(x,str) else x).hexdigest()
def check(c,m):
    if not c:raise ValueError(m)

def helper():
    path=HERE/"score_textvqa.py"
    check(sha(path.read_bytes())=="4fce16b5cba7797890be7d3ad73479a3492aaf7404b65c281860fb2a61c69835","scorer changed")
    spec=importlib.util.spec_from_file_location("_locked_score_dev48",path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
_h=helper()
score=_h.score
load_preds=_h.load_preds

@lru_cache(None)
def index():
    lock=(HERE/'sources.lock.json').read_bytes()
    check(sha(lock)==LOCK_SHA and sha(ZIP.read_bytes())==ARCHIVE_SHA,"wrong source lock or archive")
    selected=json.loads(lock)["reserve"]
    with zipfile.ZipFile(ZIP) as z: idx=json.loads(z.read("index.json"))
    check(len(idx)==len(selected)==96,"wrong number of images")
    for n,(page,s) in enumerate(zip(idx,selected)):
        check(set(page)=={"id","sha","qs"} and page['id']==str(n) and page["sha"]==s['image'],"wrong image or order")
        check(len(page["qs"])==2 and all(set(q)=={"id","q"} for q in page["qs"]),"invalid query schema")
        check([sha(q["id"]) for q in page["qs"]]==s["questions"],"wrong question order")
    return idx
def ids():return [q["id"] for p in index() for q in p["qs"]]
def export_labels():
    qids=ids()
    check(len(qids)==len(set(qids))==192,"bad membership")
    base=HERE.parents[1]/"baseline_matrix_v3/configs/datasets/v3"
    refs=base/"textvqa_full_refs.jsonl"
    check(sha(refs.read_bytes())==REG_SHA,"wrong reference registry")
    frozen=json.loads((HERE/"sources.lock.json").read_bytes())["reserve"]
    lookup={q:s["source"] for s in frozen for q in s["questions"]}
    out={}
    with refs.open("rb") as f:
        for line in f:
            key=re.search(rb'"id"\s*:\s*"(textvqa:validation:\d+)"',line).group(1).decode()
            if sha(key) not in lookup:continue
            row=json.loads(line)
            check(key==row["id"] and key not in out and sha(row['source_cluster_id'])==lookup[sha(key)],"reference id/source mismatch")
            votes=row["answers"]
            check(len(votes)==10 and all(isinstance(v,str) for v in votes),"incomplete reference")
            out[key]=votes
    check(set(qids)==set(out),"missing labels")
    data=(json.dumps({q:out[q] for q in qids},ensure_ascii=False,separators=(',',':'))+"\n").encode()
    check(sha(data)==LABEL_SHA,"label digest mismatch")
    if LABELS.exists():check(LABELS.read_bytes()==data,"no overwrite permitted")
    else:
        with LABELS.open('xb') as f:f.write(data)
    print("PASS",len(out),"references",len(data),"bytes",sha(data))
@lru_cache(None)
def labels():
    raw=LABELS.read_bytes()
    check(sha(raw)==LABEL_SHA,"unexpected labels")
    d=json.loads(raw)
    check(list(d)==ids(),"question order or reference ids do not match")
    return d
def score_id(question_id,prediction):
    return score(prediction,labels()[question_id])
def evaluate(predictions):
    check(set(predictions)==set(ids()),"missing or unexpected question ids")
    pages={x['id']:[score_id(q['id'],predictions[q['id']]) for q in x["qs"]] for x in index()}
    return dict(n_images=len(pages),n_questions=len(predictions),
                mean=statistics.mean(statistics.mean(v) for v in pages.values()),
                first=statistics.mean(v[0] for v in pages.values()),
                second=statistics.mean(v[1] for v in pages.values()),
                both_full_credit=sum(min(v)==1.0 for v in pages.values()),per_image=pages)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--labels",action="store_true")
    p.add_argument("--pred",type=Path,help="JSONL, one {id: question id, pred: raw prediction} per question")
    a=p.parse_args()
    if a.labels:export_labels()
    if a.pred:print(json.dumps(evaluate(load_preds(a.pred)),ensure_ascii=False))
    if not a.labels and not a.pred:p.error("use --labels or --pred")
