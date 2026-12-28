"""Offline DocVQA labels and scoring. No inference outputs are needed to export labels."""
from pathlib import Path
from functools import lru_cache
from statistics import mean
import argparse,hashlib,importlib.util,json,zipfile
HERE=Path(__file__).resolve().parent
ZIP_SHA={"dev32":"6c3321bf84ed13103c8524125df99778720657915815b36796b547af25e15118",
         "confirm72":"ccd1a90bd41d6c22acd52f773e3f31bd84e1fea014062f21efd1221d1a2ae33d"}
LABEL_SHA={"dev32":"87e63975e1de6ddad74b8ee8f4be0e2d86cdd418ea6bba016edad7aeb01739b8",
           "confirm72":"b766514570b66782e0ea6d6605d322ba57bfd2a4458f0e2e2436ec84ce7103bd"}
LOCK_SHA="9ecefe1230df58ef8a6426bc0233575a46ab6885e65afcd4c1ff0f47372a0da9"
def require(c,msg):
    if not c:raise ValueError(msg)
def digest(b):return hashlib.sha256(b).hexdigest()
def lock():
    b=(HERE/"docnew.lock.json").read_bytes()
    require(digest(b)==LOCK_SHA,"unexpected source lock")
    return json.loads(b)
def label_path(split):
    require(split in ZIP_SHA,"use dev32 or confirm72")
    return HERE/("docnew_"+split+".labels.json")
@lru_cache(None)
def index(split):
    d=lock()
    b=HERE/("docnew_"+split+".zip")
    require(digest(b.read_bytes())==ZIP_SHA[split],"unexpected archive")
    with zipfile.ZipFile(b) as z:a=json.loads(z.read("index.json"))
    require(len(a)==len(d[split]),"incomplete archive")
    for i,(row,x) in enumerate(zip(a,d[split])):
        require(row['id']==str(i) and row['sha']==x['image'],"source order mismatch")
        require([q['id'] for q in row['qs']]==[v['id'] for v in x['rows']],"question order mismatch")
    return a
def ids(split):return [q["id"] for r in index(split) for q in r["qs"]]
def export_labels(split):
    # Import parquet dependencies only for local creation, not ordinary scoring.
    items=lock()[split]; qids=ids(split)
    spec=importlib.util.spec_from_file_location("_docnew_prepare",HERE/"prepare_docs.py")
    p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
    rows=p.projection(items,['answers'])
    answers={}
    for q in qids:
        v=rows[q]['answers']
        require(isinstance(v,list) and v and all(isinstance(z,str) for z in v),"invalid reference, no substitutions allowed")
        answers[q]=v
    data=(json.dumps(answers,ensure_ascii=False,separators=(',',':'))+'\n').encode()
    require(digest(data)==LABEL_SHA[split],"changed labels")
    p.save(label_path(split),data)
    print(split,len(qids),len(data),digest(data))
@lru_cache(None)
def labels(split):
    b=label_path(split).read_bytes()
    require(digest(b)==LABEL_SHA[split],"wrong label file")
    d=json.loads(b)
    require(list(d)==ids(split),"label order or coverage mismatch")
    return d
def canonical(x):
    require(isinstance(x,str),"expected prediction or answer string")
    return ' '.join(x.casefold().strip().split())
def distance(x,y):
    if len(x)<len(y):x,y=y,x
    row=list(range(len(y)+1))
    for i,a in enumerate(x,1):
        old=row;row=[i]
        for j,b in enumerate(y,1):
            row.append(min(row[-1]+1,old[j]+1,old[j-1]+int(a!=b)))
    return row[-1]
def score(prediction,answers):
    """Same strict threshold as the original probe. Return ANLS in [0,1]."""
    require(isinstance(answers,(list,tuple)) and len(answers)>0,"missing references")
    s=canonical(prediction)
    v=max(1-distance(s,a)/max(len(a),len(s),1) for a in map(canonical,answers))
    return v if v>0.5 else 0.0
def exact(prediction,answers):
    require(isinstance(answers,(list,tuple)) and len(answers)>0,"missing references")
    return int(canonical(prediction) in [canonical(a) for a in answers])
def vendor_rawlen(prediction,answers):
    """Optional alternative only. Uses uppercased unnormalized string length, threshold >= .5."""
    require(isinstance(answers,(list,tuple)) and len(answers)>0,"missing references")
    norm=lambda x:" ".join(x.strip().lower().split())
    def sim(a):
        den=max(len(a.upper()),len(prediction.upper()))
        return 1-distance(norm(prediction),norm(a))/den if den else 1.0
    v=max(map(sim,answers))
    return v if v>=.5 else 0.0
@lru_cache(None)
def split_map():
    d=lock()
    out={v["id"]:split for split in ZIP_SHA for r in d[split] for v in r['rows']}
    require(len(out)==208,"duplicate question id")
    return out
def score_id(question_id,prediction):
    return score(prediction,labels(split_map()[question_id])[question_id])
def exact_id(question_id,prediction):
    return exact(prediction,labels(split_map()[question_id])[question_id])
def evaluate(predictions,split=None):
    if split is None:
        choices={split_map()[q] for q in predictions}
        require(len(choices)==1,"mixed or empty input")
        split=choices.pop()
    require(set(predictions)==set(ids(split)),"missing or unknown question IDs")
    pages={r["id"]:[score_id(q["id"],predictions[q["id"]]) for q in r['qs']] for r in index(split)}
    return dict(split=split,n_images=len(pages),n_questions=len(predictions),
                mean=mean(mean(v) for v in pages.values()),first=mean(v[0] for v in pages.values()),
                second=mean(v[1] for v in pages.values()),exact=mean(exact_id(k,v) for k,v in predictions.items()),
                both_full_credit=sum(min(v)==1 for v in pages.values()),per_image=pages)
def load_preds(path):
    out={}
    with Path(path).open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():continue
            x=json.loads(line);k=x['id']
            require(k not in out,"duplicate question")
            out[k]=x['pred']
    return out
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',required=True,choices=list(ZIP_SHA))
    ap.add_argument('--labels',action='store_true')
    ap.add_argument('--pred',type=Path,help="JSONL with id and pred")
    args=ap.parse_args()
    if args.labels:export_labels(args.split)
    if args.pred:print(json.dumps(evaluate(load_preds(args.pred),args.split)))
    if not args.labels and not args.pred:ap.error("choose --labels or --pred")
