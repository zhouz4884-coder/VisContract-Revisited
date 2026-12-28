"""Read only R5 ChartQA source shards and both previous freezes.
Project images/identity first, lock the selection, then project question text.
No references, model outputs or network access are needed here.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import io,json,struct,zipfile
from PIL import Image
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/"R5"/"ChartQA"
FRESH=SOURCE.parent/"ChartQA_holdout"/"chart_fresh192.zip"
FRESH_LOCK=SOURCE.parent/"ChartQA_holdout"/"chart_fresh192.lock.json"
PLAN_SHA="7a880c9b1825085f0115e34cabedfde0b3d9aae5056b3d4358bdd5a87b1da937"
PLAN=HERE/"plan.json"
LOCK=HERE/"chart_test96.lock.json"
ARCHIVE=HERE/"chart_test96.zip"
QUESTIONS=HERE/"chart_test96.json"
OLD=SOURCE/"chartqa_val128.zip"
OLD_LOCK=SOURCE/"chartqa_val128.lock.json"

def need(value,message):
    if not value:raise ValueError(message)
def digest(x):
    return sha256(x.encode("utf8") if isinstance(x,str) else x).hexdigest()
def encode(x):
    return (json.dumps(x,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode("utf8")
def save(path,content):
    if path.exists():
        need(path.read_bytes()==content,f"Existing file changed: {path.name}")
    else:
        with path.open("xb") as f:f.write(content)
def check(path,expected):
    need(digest(path.read_bytes())==expected,f"Wrong source: {path.name}")
    return path
def inputs():
    cfg=json.loads(check(PLAN,PLAN_SHA).read_bytes())
    src=[check(SOURCE/cfg[x]["url"].split("/")[-1],cfg[x]["sha256"]) for x in ("author","mirror")]
    check(OLD,cfg["old_zip_sha256"])
    check(OLD_LOCK,cfg["old_lock_sha256"])
    check(FRESH,cfg["fresh_zip_sha256"])
    check(FRESH_LOCK,cfg["fresh_lock_sha256"])
    return cfg,*src
def pixels(blob):
    with Image.open(io.BytesIO(blob)) as img:
        need(img.format=="PNG","Unexpected image format")
        rgb=img.convert("RGB")
        return digest(struct.pack(">II",*rgb.size)+rgb.tobytes()),rgb.width,rgb.height
def make_lock(cfg,src,mirror):
    original=pq.read_table(src,columns=["type","image","imgname"]).to_pylist()
    duplicate=pq.read_table(mirror,columns=["human_or_machine","image"]).to_pylist()
    need(len(original)==len(duplicate)==1920,"Split length mismatch")
    groups=cfg["schedule"]
    need(groups==["human","generated"] and cfg["target"]==96,"Group scheme")
    previous=[]
    for path,locked,size in ((OLD,OLD_LOCK,128),(FRESH,FRESH_LOCK,192)):
        ref=json.loads(locked.read_bytes())["selection"]
        need(len(ref)==size,"Wrong old freeze")
        with zipfile.ZipFile(path) as old:
            need(len(old.namelist())==size+1 and old.testzip() is None,"Old ZIP damaged")
            for pos,record in enumerate(ref):
                raw=old.read(f"{pos}.jpg")
                pix,_,_=pixels(raw)
                given=original[record["source_row"]]
                need(record["id"]==str(pos) and record["imgname"]==given["imgname"],"Old identity mismatch")
                need(raw==given["image"] and digest(raw)==record["sha"] and pix==record["pixel_sha"],"Old pixel mismatch")
        previous.extend(ref)
    need(len(previous)==320, "Incomplete old sets")
    keys=cfg["exclusion"]
    guards={key:{v[key] for v in previous} for key in keys}
    need(all(len(items)==320 for items in guards.values()),"Old duplicate")
    pixels_seen={}
    rows={}
    pools={g:defaultdict(list) for g in groups}
    skipped=[]
    for idx,(a,b) in enumerate(zip(original,duplicate)):
        blob=a["image"]
        need(blob==b["image"]["bytes"],"Mirror byte difference")
        g={"human":"human","augmented":"generated"}[a["type"]]
        need(g==groups[b["human_or_machine"]],"Mirror type difference")
        sha=digest(blob)
        if sha not in pixels_seen:pixels_seen[sha]=pixels(blob)
        h,w,ht=pixels_seen[sha]
        row=dict(source_row=idx,group=g,imgname=a["imgname"],sha=sha,pixel_sha=h,width=w,height=ht,fmt="PNG")
        if any(row[k] in guards[k] for k in keys):
            skipped.append(idx)
            continue
        rows[idx]=row
        pools[g][h].append(idx)
    need(set(skipped).issuperset(guards["source_row"]),"Old row not excluded")
    # Image aliases must also be blocked regardless of which question was asked.
    need(not set().union(*pools.values()) & guards["pixel_sha"],"Old image resurfaced")
    version=cfg["version"]
    def rank(g,h):return digest(f"{version}|img|{g}|{h}")
    queues={g:iter(sorted(pools[g],key=lambda h:(rank(g,h),h))) for g in groups}
    chosen=[]
    used={k:set() for k in keys}
    for ordinal in range(cfg["target"]):
        g=groups[ordinal%2]
        for h in queues[g]:
            if h in used["pixel_sha"]:continue
            def question_rank(j):return digest(f"{version}|question|{g}|{h}|{j}")
            r=min(pools[g][h],key=lambda j:(question_rank(j),j))
            if any(rows[r][key] in used[key] for key in keys):continue
            break
        else:raise ValueError("Too few eligible images")
        for key in keys:used[key].add(rows[r][key])
        chosen.append(dict(id=str(ordinal),qid=cfg["prefix"]+f"{r:04d}",image_rank=rank(g,h),
                           question_rank=question_rank(r),**rows[r]))
    for key in keys:
        need(len(used[key])==96 and not used[key]&guards[key],"Overlap "+key)
    need(not {r["qid"] for r in chosen}&{r["qid"] for r in previous},"Duplicate question ID")
    audit=dict(source_n=len(original),old_images=len(previous),excluded_rows=len(skipped),
               old_alias_rows=len(skipped)-len(previous),remaining_rows=len(rows),
               remaining_distinct_pixels=len(set().union(*pools.values())),
               remaining_distinct_per_group={g:len(pools[g]) for g in groups},
               cross_group_pixels=len(set(pools[groups[0]])&set(pools[groups[1]])),
               selection=Counter(r["group"] for r in chosen),
               overlap={k:len(used[k]&guards[k]) for k in keys})
    lock=dict(plan_sha256=PLAN_SHA,version=version,excluded_source_rows=skipped,audit=audit,selection=chosen)
    save(LOCK,encode(lock))
    return lock,original

def main():
    cfg,src,mirror=inputs()
    frozen,original=make_lock(cfg,src,mirror)
    # Selection already persisted before any question text is projected.
    questions=pq.read_table(src,columns=["query"])["query"].to_pylist()
    mirror_questions=pq.read_table(mirror,columns=["query"])["query"].to_pylist()
    need(questions==mirror_questions,"Question disagreement")
    members=[]
    external=[]
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w",compression=zipfile.ZIP_STORED) as z:
        for i,x in enumerate(frozen["selection"]):
            idx=x["source_row"]
            blob=original[idx]["image"]
            need(questions[idx].strip() and digest(blob)==x["sha"],"Missing source")
            qs=[dict(id=x["qid"],q=questions[idx])]
            members.append(dict(id=str(i),sha=x["sha"],qs=[dict(id=x["qid"])]))
            external.append(dict(index=i,id=str(i),qs=qs))
            z.writestr(zipfile.ZipInfo(f"{i}.jpg"),blob)
        z.writestr(zipfile.ZipInfo("index.json"),encode(members))
    with zipfile.ZipFile(buffer) as z:
        need(z.testzip() is None and len(z.infolist())==97,"Broken generated ZIP")
        need(json.loads(z.read("index.json"))==members,"Index mismatch")
        for x in external:
            rec=members[x["index"]]
            need(x["id"]==rec["id"] and x["qs"][0]["id"]==rec["qs"][0]["id"],"Adapter contract")
            need(digest(z.read(x["id"]+".jpg"))==rec["sha"],"Image mismatch")
    save(ARCHIVE,buffer.getvalue())
    save(QUESTIONS,encode(external))
    print(frozen["audit"])
    for f in (LOCK,ARCHIVE,QUESTIONS):print(f.name,f.stat().st_size,digest(f.read_bytes()))
if __name__=="__main__":main()

