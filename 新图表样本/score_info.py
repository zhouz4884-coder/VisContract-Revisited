"""Local InfoVQA dev probe. Label export and scoring are distinct from ZIP construction."""
import argparse,hashlib,importlib.util,json,re,zipfile,statistics
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
ZIP=HERE/'info_dev48.zip'
LABEL=HERE/'info_dev48.labels.json'
LOCK=HERE/'info_dev48.lock.json'
INPUT_HASH='ba41b8ac531c2c3f6af107da1ed5a9f1b26311d0800d79fa98d243dc799bb3c8'
LOCK_HASH='383d4cbc45ee58a4b673b11279938d4d9302a152a2f4e2c177d9895fa1b1e3b8'
LABEL_HASH='a413af94e01979398392bf1e9af97d5f5d8171a3720a79acb6c834ba57cabd78'
def ck(c,msg):
    if not c:raise ValueError(msg)
def H(b):return hashlib.sha256(b).hexdigest()
def other_scorer():
    p=HERE.parent/'新文档样本/score_docnew.py'
    ck(H(p.read_bytes())=='945483378bf9340d147988ef50b88a1eef8d8029fe45f9e9fd599cf437145b5c','DocVQA scorer changed')
    spec=importlib.util.spec_from_file_location('_locked_doc',p)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
_doc=other_scorer()
score=_doc.score
exact=_doc.exact
vendor_rawlen=_doc.vendor_rawlen
load_preds=_doc.load_preds
@lru_cache(None)
def index():
    ck(H(LOCK.read_bytes())==LOCK_HASH and H(ZIP.read_bytes())==INPUT_HASH,'wrong input or lock')
    with zipfile.ZipFile(ZIP) as z:idx=json.loads(z.read("index.json"))
    sources=json.loads(LOCK.read_bytes())["dev"]
    ck(len(idx)==len(sources)==48,"missing image")
    for j,(row,src) in enumerate(zip(idx,sources)):
        ck(row["id"]==str(j) and row["sha"]==src["image"] and len(row["qs"])==2,'image mismatch')
        for q,s in zip(row["qs"],src['questions']):
            ck(q["id"]==s["id"] and H(q["q"].encode())==s['sha'],'question mismatch')
    return idx
def ids():return [q["id"] for r in index() for q in r["qs"]]
def export_labels():
    qids=ids()
    ck(len(qids)==len(set(qids))==96,'invalid ids')
    src={q['id']:x['source'] for x in json.loads(LOCK.read_bytes())["dev"] for q in x['questions']}
    reg=HERE.parents[1]/"baseline_matrix_v3/configs/datasets/v3/infovqa_full_refs.jsonl"
    ck(H(reg.read_bytes())=='6d595fb2f0a2f439197b3963329859547b409ce50019da2f50a2d4e74dd6b06b','wrong source labels')
    a={}
    with reg.open("rb") as f:
        for line in f:
            no=re.search(rb'"id"\s*:\s*"infovqa:validation:(\d+)"',line).group(1).decode()
            id_='info:'+no
            if id_ not in src:continue
            x=json.loads(line)
            ck(x['id']=='infovqa:validation:'+no and H(x['source_cluster_id'].encode())==src[id_] and id_ not in a,'label join mismatch')
            ck(isinstance(x['answers'],list) and len(x['answers'])>0 and all(isinstance(v,str) for v in x['answers']),'invalid labels')
            a[id_]=x['answers']
    ck(set(a)==set(qids),'incomplete labels')
    data=(json.dumps({q:a[q] for q in qids},ensure_ascii=False,separators=(',',':'))+'\n').encode()
    ck(H(data)==LABEL_HASH,'changed references')
    if LABEL.exists():ck(data==LABEL.read_bytes(),'refusing overwrite')
    else:
        with LABEL.open("xb") as f:f.write(data)
    print('PASS',len(a),'questions',len(data),'bytes',H(data))
@lru_cache(None)
def labels():
    raw=LABEL.read_bytes()
    ck(H(raw)==LABEL_HASH,"labels changed")
    d=json.loads(raw);ck(list(d)==ids(),"id order mismatch")
    return d
def score_id(question_id,prediction):return score(prediction,labels()[question_id])
def exact_id(question_id,prediction):return exact(prediction,labels()[question_id])
def evaluate(predictions):
    ck(set(predictions)==set(ids()),'missing or unexpected qids')
    vals={r['id']:[score_id(q['id'],predictions[q['id']]) for q in r['qs']] for r in index()}
    return dict(split="info_dev48",n_images=len(vals),n_questions=len(predictions),
                mean=statistics.mean(statistics.mean(row) for row in vals.values()),
                first=statistics.mean(row[0] for row in vals.values()),second=statistics.mean(row[1] for row in vals.values()),
                exact=statistics.mean(exact_id(k,v) for k,v in predictions.items()),
                both_full_credit=sum(min(row)==1 for row in vals.values()),per_image=vals)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--labels",action="store_true")
    ap.add_argument("--pred",type=Path,help="JSONL with id and raw pred")
    a=ap.parse_args()
    if a.labels:export_labels()
    if a.pred:print(json.dumps(evaluate(load_preds(a.pred))))
    if not a.labels and not a.pred:ap.error("choose --labels or --pred")
