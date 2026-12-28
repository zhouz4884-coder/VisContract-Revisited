"""No predictions and no label column. Choose by pixel hash, then by source row hash.
Run with python -B prepare.py. See score_chart.py for separate offline reference extraction.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import io, json, struct, zipfile
import pyarrow.parquet as pq
from PIL import Image
from fetch import HERE, OFF_DATA, OFF_SHA, OFF_SIZE, OFF_URL, DATA, SHA, URL, checked

def require(ok,msg):
    if not ok: raise ValueError(msg)
def digest(b):
    return sha256(b.encode("utf-8") if isinstance(b,str) else b).hexdigest()
def encoded(obj):
    return (json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode("utf-8")
def save(path,b):
    if path.exists():
        require(path.read_bytes()==b,f"Refusing to replace {path.name}")
        return
    with path.open("xb") as f: f.write(b)

GROUP=("human","generated")
PREFIX="chartqa|val|128|v1"
ARCHIVE=HERE/"chartqa_val128.zip"
LOCK=HERE/"chartqa_val128.lock.json"

def pixels(b):
    with Image.open(io.BytesIO(b)) as im:
        raw=im.convert("RGB")
        return digest(struct.pack(">II",*im.size)+raw.tobytes()),im.format,im.size

def plan():
    require(checked() and checked(OFF_DATA,OFF_SIZE,OFF_SHA),"Verify Parquet digests")
    # Physical column projection only, never read labels or questions for ranking.
    author=pq.read_table(OFF_DATA,columns=["image","type","imgname"]).to_pylist()
    mirror=pq.read_table(DATA,columns=["image","human_or_machine"]).to_pylist()
    require(len(author)==len(mirror)==1920,"Unexpected split")
    pools={g:defaultdict(list) for g in GROUP}
    metadata={}
    raw_hashes=set()
    for idx,(a,m) in enumerate(zip(author,mirror)):
        require(a["image"]==m["image"]["bytes"],"Mirror image mismatch")
        group={"human":"human","augmented":"generated"}[a["type"]]
        require(group==GROUP[m["human_or_machine"]],"Mirror group mismatch")
        raw=a["image"]
        sha=digest(raw)
        raw_hashes.add(sha)
        h,fmt,size=pixels(raw)
        pools[group][h].append(idx)
        metadata[idx]=dict(source_row=idx,group=group,pixel_sha=h,sha=sha,fmt=fmt,
                           width=size[0],height=size[1],imgname=a["imgname"])
    by_group={g:sum(map(len,pools[g].values())) for g in GROUP}
    require(by_group==dict(human=960,generated=960),"Group sizes")
    common=set(pools["human"]) & set(pools["generated"])
    pool_info=dict(rows=len(author),questions=by_group,filenames=len({a["imgname"] for a in author}),
                   raw_images=len(raw_hashes),pixel_images=len(set().union(*pools.values())),
                   unique_pixels={g:len(pools[g]) for g in GROUP},pixels_in_both_groups=len(common))
    def rank(g,h):return digest(f"{PREFIX}|img|{g}|{h}")
    def order(g):return iter(sorted(pools[g],key=lambda h:(rank(g,h),h)))
    queue={g:order(g) for g in GROUP}
    used=set()
    locked=[]
    for n in range(128):
        g=GROUP[n%2]
        h=next(k for k in queue[g] if k not in used)
        used.add(h)
        def qrank(idx):return digest(f"{PREFIX}|question|{g}|{h}|{idx}")
        idx=min(pools[g][h],key=lambda r:(qrank(r),r))
        locked.append(dict(id=str(n),qid=f"chart:val:{idx:04d}",image_rank=rank(g,h),
                           question_rank=qrank(idx),**metadata[idx]))
    for key in ("source_row","sha","pixel_sha","qid","imgname"):
        require(len(set(x[key] for x in locked))==128,"Duplicate "+key)
    lock=dict(version=PREFIX,sources={"author":{"url":OFF_URL,"sha":OFF_SHA},
              "mirror":{"url":URL,"sha":SHA}},pool=pool_info,selection=locked)
    save(LOCK,encoded(lock))
    return lock,author

def main():
    lock,author=plan()
    # Selection on disk precedes question projection. Labels stay unprojected.
    questions=pq.read_table(OFF_DATA,columns=["query"])["query"].to_pylist()
    mirror=pq.read_table(DATA,columns=["query"])["query"].to_pylist()
    require(questions==mirror,"Question mismatch")
    data=io.BytesIO()
    records=[]
    with zipfile.ZipFile(data,"w",compression=zipfile.ZIP_STORED) as z:
        for item in lock["selection"]:
            idx=item["source_row"]
            raw=author[idx]["image"]
            require(digest(raw)==item["sha"],"Wrong image")
            require(isinstance(questions[idx],str) and questions[idx].strip(),"Missing question")
            z.writestr(zipfile.ZipInfo(item["id"]+".jpg"),raw)
            records.append(dict(id=item["id"],sha=item["sha"],qs=[dict(id=item["qid"],q=questions[idx])]))
        z.writestr(zipfile.ZipInfo("index.json"),encoded(records))
    with zipfile.ZipFile(data) as z:
        require(z.testzip() is None and len(z.infolist())==129,"ZIP validation")
        require(json.loads(z.read("index.json"))==records,"Question order")
        for item in lock["selection"]:
            raw=z.read(item["id"]+".jpg")
            require(pixels(raw)[0]==item["pixel_sha"],"Reopen from ZIP failed")
            require(digest(raw)==item["sha"],"Mismatched source")
    save(ARCHIVE,data.getvalue())
    print(lock["pool"])
    print(Counter(x["fmt"] for x in lock["selection"]))
    for p in [LOCK,ARCHIVE]:print(p.name,len(p.read_bytes()),digest(p.read_bytes()))

if __name__=="__main__": main()

