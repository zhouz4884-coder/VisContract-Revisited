"""Independent offline ChartQA relaxed scoring. Python standard library only.
Scoring returns fractions in [0,1]. Default preserves the lmms-eval prediction string.
References and full Parquets never belong in an inference package.
"""
from __future__ import annotations
import argparse, hashlib, json, zipfile
from functools import lru_cache
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ZIP_SHA="6f588d6cfe9978a13a52ca5b8691a4de6122b31957b4d6aeed58c5c2881d408d"
LOCK_SHA="35166c55a39eb348589ac0fbb622fd7d7f2080fcf97a13a6079df96a37bb5d97"
LABEL_SHA="cf02fb42e929aaf887139a92aa7bef3d2870e69cca748fe4a45fd55ed0316b66"

def require(cond,msg):
    if not cond:raise ValueError(msg)
def checked(suffix,expected):
    path=HERE/("chartqa_val128."+suffix)
    require(hashlib.sha256(path.read_bytes()).hexdigest()==expected,f"Wrong digest for {path.name}")
    return path

@lru_cache(None)
def lock():
    return json.loads(checked("lock.json",LOCK_SHA).read_bytes())["selection"]

@lru_cache(None)
def index():
    with zipfile.ZipFile(checked("zip",ZIP_SHA)) as z:
        rows=json.loads(z.read("index.json"))
        require(z.testzip() is None and len(rows)==len(lock())==128,"Broken ZIP")
        require(sorted(z.namelist())==sorted(["index.json"]+[f"{i}.jpg" for i in range(128)]),"Unexpected ZIP entries")
        for i,(r,ref) in enumerate(zip(rows,lock())):
            require(set(r)=={"id","sha","qs"} and len(r["qs"])==1,"Invalid record")
            require(set(r["qs"][0])=={"id","q"} and r["qs"][0]["q"].strip(),"Unexpected question")
            require(r["id"]==str(i)==ref["id"] and r["qs"][0]["id"]==ref["qid"],"Invalid IDs")
            require(hashlib.sha256(z.read(f"{i}.jpg")).hexdigest()==r["sha"]==ref["sha"],"Image mismatch")
            require(ref["group"]==("human","generated")[i%2],"Group mismatch")
    for key in ("pixel_sha","sha","qid","source_row"):
        require(len({r[key] for r in lock()})==128,"Duplicate "+key)
    return rows

def ids(start=0,stop=128):
    require(0<=start<stop<=128,"Use a nonempty [start,stop) subset of 0..127")
    return [r["qs"][0]["id"] for r in index()[start:stop]]

@lru_cache(None)
def labels():
    data=json.loads(checked("labels.json",LABEL_SHA).read_bytes())
    require(list(data)==ids() and all(len(v)==1 and isinstance(v[0],str) for v in data.values()),"Wrong references")
    return data

def number(text):
    try:
        if text.endswith("%"):return float(text.rstrip("%"))/100
        return float(text)
    except ValueError:
        return None

def relaxed(prediction,target):
    """Behavior follows the lmms-eval ChartQA utility, including text fallback for zero."""
    require(isinstance(prediction,str) and isinstance(target,str),"Expected text prediction and target")
    y=number(target)
    p=number(prediction)
    if y is None or y==0 or p is None:
        return int(target.lower()==prediction.lower())
    return int(abs(y-p)/abs(y)<=.05)

def score(prediction,answers):
    if isinstance(answers,str):answers=[answers]
    require(isinstance(answers,(list,tuple)) and len(answers)>0,"Missing answers")
    return max(relaxed(prediction,a) for a in answers)

def score_id(question_id,prediction):
    return score(prediction,labels()[question_id])

def exact_id(question_id,prediction):
    require(isinstance(prediction,str),"Expected text prediction")
    return int(prediction in labels()[question_id])

def evaluate(predictions,start=0,stop=128):
    keys=ids(start,stop)
    require(set(predictions)==set(keys),"Missing, extra, or mismatched question IDs")
    require(all(isinstance(v,str) for v in predictions.values()),"Expected text predictions")
    vals={q:score_id(q,predictions[q]) for q in keys}
    def summary(group):
        sub=[r["qid"] for r in lock()[start:stop] if group is None or r["group"]==group]
        if not sub:return {"n":0,"mean":None,"exact":None,"qwen_strip":None}
        return dict(n=len(sub),mean=mean(vals[q] for q in sub),
                    exact=mean(exact_id(q,predictions[q]) for q in sub),
                    qwen_strip=mean(score_id(q,predictions[q].strip()) for q in sub))
    return dict(split="val",start=start,stop=stop,n_images=len(keys),n_questions=len(keys),
                **summary(None),human=summary("human"),generated=summary("generated"),per_question=vals)

def load_preds(path):
    preds={}
    with Path(path).open(encoding="utf-8-sig") as f:
        for ln,line in enumerate(f,1):
            if not line.strip():continue
            o=json.loads(line)
            k=o["id"]
            require(isinstance(k,str) and k not in preds and isinstance(o["pred"],str),f"Bad or duplicate entry on line {ln}")
            preds[k]=o["pred"]
    return preds

def tests():
    cases=[("105","100",1),("106","100",0),("-21","-20",1),
           ("0","0",1),("0.0","0",0),("25%","0.25",1),("25%","25",0),
           ("1,000","1000",0),("YES","Yes",1),("YES ","Yes",0),("1 km","1",0),
           ("[2,1]","[1,2]",0),("","hello",0)]
    for p,y,r in cases:require(relaxed(p,y)==r,"Synthetic case failed")
    ref={q:labels()[q][0] for q in ids()}
    require(evaluate(ref)["mean"]==1 and evaluate(ref)["exact"]==1,"Self score")
    require(evaluate({q:"" for q in ids()})["mean"]==0,"Empty predictions")
    report=evaluate({q:ref[q] for q in ids(12,128)},12,128)
    require(report["human"]["n"]==report["generated"]["n"]==58,"Split error")
    try:evaluate({})
    except ValueError:pass
    else:raise AssertionError("Incomplete predictions accepted")
    print("PASS 128 distinct images, 64+64 questions, manifest, hashes and scoring edge cases")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pred",type=Path,help="JSONL of id (question id) and pred (string)")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,default=128)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:tests()
    if args.pred:print(json.dumps(evaluate(load_preds(args.pred),args.start,args.stop)))
    if not args.pred and not args.self_test:p.error("Specify --pred or --self-test")

