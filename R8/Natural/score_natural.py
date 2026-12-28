"""Local-only VisDial binary diagnostics and 100-way ranking. No network/model calls."""
from pathlib import Path
from functools import lru_cache
from statistics import mean
import argparse, json, re, math, hashlib
HERE=Path(__file__).resolve().parent
HASH={
"json":"eba72bb6e0c183c27f3e8daf8131e3600082464878268be7be19d8dd65434167",
"audit.json":"4c8b10344516214389e5cef7cb817ebc4639d5046e8797abc1e55b43ed4aa024",
"labels.json":"2eaa25241250bc01c1e543471325acfc54adaa220af135b708ebbe394a15d383",
"options.json":"4ee3066e83dc816e7876563c1229fabe32ef0391892ad6f1358688eddd562340"}
def require(c,msg):
    if not c:raise ValueError(msg)
@lru_cache(None)
def load(suffix):
    raw=(HERE/("natural64."+suffix)).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==HASH[suffix],"Checksum "+suffix)
    return json.loads(raw)
def ids(start=0,stop=64):
    require(0<=start<stop<=64,"Bad half-open interval")
    return [r["qs"][0]["id"] for r in load("json")[start:stop]]
def label_id(key):
    """Local reference polarity for a target question ID, not an image ID."""
    return load("labels.json")[key]["binary"]
def parse(text,allow_tail=False):
    require(isinstance(text,str),"Prediction must be a string")
    s=text.strip().lower()
    hit=re.match(r"^(yes|no)\b",s) if allow_tail else re.fullmatch(r"(yes|no)[.!?]?",s)
    return hit.group(1) if hit else None
def score_id(key,text):
    """Main diagnostic. Unparseable replies receive zero."""
    return int(parse(text)==label_id(key))
def score_prefix_id(key,text):
    return int(parse(text,True)==label_id(key))
def dense_binary_id(key,text):
    """Relevance of literal yes/no candidate only; not NDCG."""
    y=parse(text)
    t=load("labels.json")[key]
    return 0. if y is None else t["relevance"][t[y+"_index"]]
def ranking_id(key,scores):
    """100 higher-is-better candidate scores in source order. Linear relevance; K=#nonzero."""
    t=load("labels.json")[key]
    require(isinstance(scores,(tuple,list)) and len(scores)==100 and all(type(x) in (float,int) and math.isfinite(x) for x in scores),"100 finite scores required")
    rel=t["relevance"]
    order=sorted(range(100),key=lambda i:(-scores[i],i))
    k=sum(x>0 for x in rel)
    require(k>0,"Empty dense target")
    dcg=lambda v:sum(x/math.log2(j+2) for j,x in enumerate(v[:k]))
    ndcg=dcg([rel[i] for i in order])/dcg(sorted(rel,reverse=True))
    rank=1+order.index(t["gt_index"])
    return dict(ndcg=ndcg,mrr=1/rank,r1=int(rank==1),r5=int(rank<=5),r10=int(rank<=10),
                mean_rank=rank,has_ties=int(len(set(scores))<100))
def evaluate(predictions,start=0,stop=64,rank=False):
    keys=ids(start,stop)
    require(set(predictions)==set(keys),"Missing, extra, or mixed IDs")
    if rank:
        scored=[ranking_id(key,predictions[key])for key in keys]
        return dict(n=len(keys),**{k:mean(a[k] for a in scored)for k in scored[0]})
    def agg(qs):
        if not qs:return {"n":0}
        return dict(n=len(qs),strict=mean(score_id(k,predictions[k]) for k in qs),
            initial_word=mean(score_prefix_id(k,predictions[k]) for k in qs),
            relevance_yes_no=mean(dense_binary_id(k,predictions[k])for k in qs),
            invalid=sum(parse(predictions[k]) is None for k in qs),
            yes_predictions=sum(parse(predictions[k])=="yes" for k in qs),
            yes_targets=sum(label_id(k)=="yes" for k in qs))
    data=load("audit.json")["selected"][start:stop]
    flags={"all":lambda r:True,"core_reference":lambda r:r["marker"] in ("pronoun","dialogue"),
           "explicit_prior_addition":lambda r:r["marker"]=="dialogue",
           "other_or_set":lambda r:r["marker"]=="ellipsis",
           "text_hint":lambda r:bool(r["possible_text_hint"]),
           "no_flagged_clue":lambda r:not r["possible_text_hint"] and not r["ambiguous"],
           "original_literal":lambda r:load("labels.json")[r["qid"]]["original"] in ("yes","no"),
           "yes":lambda r:label_id(r["qid"])=="yes","no":lambda r:label_id(r["qid"])=="no"}
    return {name:agg([r["qid"] for r in data if f(r)])for name,f in flags.items()}
def load_predictions(path,rank=False):
    out={}
    with Path(path).open(encoding="utf-8-sig")as f:
        for line in f:
            if not line.strip():continue
            row=json.loads(line)
            require(row["id"] not in out,"Duplicate target")
            out[row["id"]]=row["scores" if rank else "pred"]
    return out
def tests():
    keys=ids()
    labels=load("labels.json")
    require(len(keys)==64 and keys==list(labels)==list(load("options.json")),"Misaligned files")
    require(parse(" Yes. ")=="yes" and parse("no way")is None and parse("yes/no") is None and parse(" NO!")=="no","Wrong text boundaries")
    for k in keys:
        t=labels[k]
        opt=load("options.json")[k]
        require(len(opt)==len(t["relevance"])==100 and opt[t["gt_index"]]==t["original"],"Invalid ranking source")
        require(t["relevance"][t["gt_index"]]>=.6 and dense_binary_id(k,label_id(k))>=.6,"Relevance threshold")
        require(abs(ranking_id(k,t["relevance"])["ndcg"]-1)<1e-12,"NDCG identity")
        scores=[0.]*100
        scores[t["gt_index"]]=1.
        require(ranking_id(k,scores)["r1"]==1 and ranking_id(k,scores)["mrr"]==1,"Bad rank")
    require(evaluate({k:label_id(k)for k in keys})["all"]["strict"]==1,"Self-score")
    for y in ["yes","no"]:
        require(evaluate({k:y for k in keys})["all"]["strict"]==.5,"Constant baseline")
    require(evaluate({k:""for k in keys})["all"]["invalid"]==64,"Invalid fallback")
    print("PASS 64 distinct targets, binary and 100-way score tests")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pred",type=Path)
    p.add_argument("--rank",action="store_true")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int,default=64)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:tests()
    if a.pred:print(json.dumps(evaluate(load_predictions(a.pred,a.rank),a.start,a.stop,a.rank),ensure_ascii=False))
    if not (a.pred or a.self_test):p.error("Choose --self-test or --pred")

