"""Offline VizWiz answer score for the locked same-question pairs. No network or models."""
from pathlib import Path
from functools import lru_cache
from zipfile import ZipFile
from statistics import mean
from hashlib import sha256
import re
import argparse
import json

ROOT=Path(__file__).resolve().parent
SHA_ZIP="1142898efaa9ebf5af1934cd6132076dfb52c0d2d586a336f6aee1d590a47d06"
SHA_JSON="01f217cc7b6bb46aec6e778e18bd24ed5b3707da6468d944b39271ddccff55f3"
SHA_LOCAL="b44ac9081df28d02c3fd2edda485c6354531b07cf063d4b734c997b80576147c"
SHA_GEOMETRY="8949790461b5a660d2f61dd3aa5e142c6cc7a93617c21ae4f2c4a9b09f802959"


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def checked(filename,h):
    b=(ROOT/filename).read_bytes()
    check(sha256(b).hexdigest()==h, "Changed artifact " + filename)
    return b


@lru_cache(None)
def metadata():
    return json.loads(checked("grounding.local.json",SHA_LOCAL))


@lru_cache(None)
def index():
    rows=json.loads(checked("viz64.json",SHA_JSON))
    check(len(rows)==len(metadata()["items"])==64,"Bad panel length")
    check(len({x["sha"] for x in rows})==64,"Repeated encoded image")
    for i,(x,y) in enumerate(zip(rows,metadata()["items"])):
        check(x["index"]==y["index"]==i and x["id"]==str(i) and y["pair"]==i//2 and y["partner"]==(i^1),"Bad pairing")
        check(len(x["qs"])==1 and x["qs"][0]["id"]==y["qid"]==f"r8viz:{i:03d}","Bad question ID")
        check(x["qs"][0]["q"]==rows[i^1]["qs"][0]["q"],"Different paired question text")
    return rows


def ids():
    return [x["qs"][0]["id"] for x in index()]


@lru_cache(None)
def keys():
    return {key:i for i,key in enumerate(ids())}


def pair_id(key):
    return keys()[key]//2


def region(key):
    """Display-oriented x,y pixel coordinates and width, height. For evaluation only."""
    item=metadata()["items"][keys()[key]]
    return dict(width=item["width"],height=item["height"],polygon=item["polygon"],area=item["area"])


def normalize(text):
    """VizWiz official API preprocessing of the predicted answer only."""
    check(isinstance(text,str),"Expected raw answer string")
    spec=metadata()["normalizer"]
    src=text.replace("\n"," ").replace("\t"," ").strip()
    result=src
    digits=re.search(r"\d,\d",src) is not None
    for mark in spec["punct"]:
        remove=digits or mark+" " in src or " "+mark in src
        result=result.replace(mark, "" if remove else " ")
    result=re.sub(r"(?!<=\d)\.(?!\d)","",result,count=32)
    words=[spec["manualMap"].get(x,x) for x in result.lower().split()]
    return " ".join(spec["contractions"].get(w,w)for w in words if w not in spec["articles"])


def score_id(key,text):
    """0, .3, .6, .9 or 1. Exclude each annotator once, then average over all ten."""
    ref=metadata()["items"][keys()[key]]["votes"]
    check(len(ref)==10,"Wrong number of votes")
    n=ref.count(normalize(text))
    return min(1.,3*n/10.)


def evaluate(predictions):
    check(set(predictions)==set(ids()),"Incomplete or extra IDs")
    v=[score_id(k,predictions[k]) for k in ids()]
    pair=[min(v[i:i+2]) for i in range(0,64,2)]
    return dict(n_questions=64,n_pairs=32,mean=mean(v),pair_min=mean(pair),
                both_full=mean(int(s==1)for s in pair),per_pair_min=pair)


def verify():
    import io,zlib
    from PIL import Image,ImageOps
    raw=checked("viz64.zip",SHA_ZIP)
    geometry=json.loads(checked("geometry.local.json",SHA_GEOMETRY))
    panel=metadata()["items"]
    assert len(set(v["source"]for v in panel))==64
    assert len({v["qs"][0]["q"]for v in index()})==32
    with ZipFile(io.BytesIO(raw))as z:
        check(z.testzip()is None and len(z.infolist())==65 and all(x.compress_type==0 for x in z.infolist()),"Bad ZIP")
        check(index()==[dict(index=i,**item) for i,item in enumerate(json.loads(z.read("index.json")))],"Index mismatch")
        for i,(row,y)in enumerate(zip(index(),panel)):
            check(set(row)=={"id","index","sha","qs"} and set(row["qs"][0])=={"id","q"},"Unexpected input fields")
            b=z.read(f"{i}.jpg")
            check(sha256(b).hexdigest()==row["sha"] and zlib.crc32(b)==y["crc"],"Wrong JPEG")
            with Image.open(io.BytesIO(b)) as original:
                check(original.format=="JPEG" and list(original.size)==geometry[i]["raw"],"Image mismatch")
                im=ImageOps.exif_transpose(original)
                check(im.size==(y["width"],y["height"]),"EXIF orientation mismatch")
            other=panel[i^1]
            # If normalized predictions are the same, disjoint raw support rules out two positive scores.
            check(set(y["votes"]).isdisjoint(other["votes"]),"Official answer overlap")
            check(set(map(normalize,y["votes"])).isdisjoint(map(normalize,other["votes"])),"Normalized overlap")
            for x in y["votes"]+y["grounding_votes"]:
                check(score_id(other["qid"],x)==0,"Cross-pair credit")
                s=normalize(x)
                loo=mean(min(1.,sum(z==s for j,z in enumerate(y["votes"]) if j!=k)/3.) for k in range(10))
                check(abs(loo-score_id(y["qid"],x))<1.e-12,"Leave-one-out error")
            check(score_id(y["qid"],y["most_common"])==1,"Grounding answer must be eligible")
            g=region(y["qid"])
            check(.01<=g["area"]<.5 and all(0<=x<=g["width"] and 0<=v<=g["height"]for x,v in g["polygon"]),"Polygon")
    pred={y["qid"]:y["most_common"]for y in panel}
    check(evaluate(pred)["pair_min"]==1,"Self-score")
    blind={y["qid"]:panel[2*y["pair"]]["most_common"]for y in panel}
    check(evaluate(blind)["mean"]==.5 and evaluate(blind)["pair_min"]==0,"Blind ceiling")
    print("PASS 64 images, 32 identical-text pairs, disjoint votes, EXIF alignment and scoring")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--verify",action="store_true")
    cli.add_argument("--pred",type=Path,help="JSONL rows with id, pred")
    args=cli.parse_args()
    if args.verify:
        verify()
    if args.pred:
        preds={}
        for line in args.pred.read_text("utf-8-sig").splitlines():
            if line.strip():
                x=json.loads(line)
                check(x["id"]not in preds,"Duplicate")
                preds[x["id"]]=x["pred"]
        print(json.dumps(evaluate(preds)))
    if not args.verify and not args.pred:
        cli.error("Use --verify or --pred")
