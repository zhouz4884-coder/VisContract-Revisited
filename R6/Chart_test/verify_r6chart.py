"""Independent check of the old and fresh archives. No labels or model output needed."""
import ast,io,json,struct,zipfile
from collections import Counter
from hashlib import sha256
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq

BASE=Path(__file__).resolve().parent
OLD=BASE.parents[1]/"R5"/"ChartQA"
FRESH=OLD.parent/"ChartQA_holdout"

def require(cond,why):
    if not cond:raise ValueError(why)
def digest(b):
    return sha256(b).hexdigest()
def functions(path):
    return {t.name:ast.dump(t) for t in ast.parse(path.read_text(encoding="utf8")).body
            if isinstance(t,ast.FunctionDef) and t.name in {"number","relaxed","score","exact_id"}}

def check(path,basename,size,src):
    rows=json.loads((path/(basename+".lock.json")).read_bytes())["selection"]
    fresh=size!=128
    side=json.loads((path/(basename+".json")).read_bytes()) if fresh else None
    result={k:set() for k in ["image_bytes","pixels","source_row","imgname","qid"]}
    counts=Counter()
    with zipfile.ZipFile(path/(basename+".zip")) as archive:
        require(archive.testzip() is None,"Damaged ZIP")
        require(sorted(archive.namelist())==sorted([f"{i}.jpg" for i in range(size)]+["index.json"]),"Extra files")
        require(all(v.compress_type==zipfile.ZIP_STORED and not v.comment for v in archive.infolist()) and not archive.comment,"ZIP contents")
        records=json.loads(archive.read("index.json"))
        require(len(records)==len(rows)==size,"Missing rows")
        if fresh:require(len(side)==size,"Missing sidecar rows")
        for i,(x,y) in enumerate(zip(records,rows)):
            require(set(x)=={"id","sha","qs"} and x["id"]==y["id"]==str(i),"Bad image row")
            require(len(x["qs"])==1 and set(x["qs"][0])==({"id"} if size==96 else {"id","q"}),"Bad question")
            if size==192:require(side[i]=={"index":i,"id":str(i),"qs":x["qs"]},"Bad external row")
            source=y["source_row"]
            z=src[source]
            pref={128:"chart:val:",192:"chart:fresh192:",96:"r6chart:"}[size]
            expected={"id":pref+f"{source:04d}","q":z["query"]}
            if size==96:
                require(side[i]==dict(index=i,id=str(i),qs=[expected]),"Bad separated text")
                require(x["qs"]==[{"id":expected["id"]}],"Wrong fresh ID")
            else:require(x["qs"]==[expected],"Wrong legacy question")
            require(x["qs"][0]["id"]==y["qid"],"Mismatch source ID")
            blob=archive.read(f"{i}.jpg")
            require(blob==z["image"] and digest(blob)==x["sha"]==y["sha"],"Wrong image")
            with Image.open(io.BytesIO(blob)) as f:
                require(f.format=="PNG","Source recompressed")
                rgb=f.convert("RGB")
                signature=(rgb.width,rgb.height,digest(rgb.tobytes()))
                require(digest(struct.pack(">2I",rgb.width,rgb.height)+rgb.tobytes())==y["pixel_sha"],"Pixel mismatch")
            g={"human":"human","augmented":"generated"}[z["type"]]
            require(y["group"]==g==("human","generated")[i%2] and y["imgname"]==z["imgname"],"Source identity mismatch")
            counts[g]+=1
            for k,v in zip(result,[digest(blob),signature,source,z["imgname"],x["qs"][0]["id"]]):result[k].add(v)
    require(counts=={"human":size//2,"generated":size//2} and all(len(v)==size for v in result.values()),"Repeated or unbalanced")
    return result

def main():
    plan=json.loads((BASE/"plan.json").read_bytes())
    source=OLD/plan["author"]["url"].split("/")[-1]
    require(digest(source.read_bytes())==plan["author"]["sha256"],"Public source changed")
    src=pq.read_table(source,columns=["imgname","image","query","type"]).to_pylist()
    older=check(OLD,"chartqa_val128",128,src)
    prior=check(FRESH,"chart_fresh192",192,src)
    require(not any(older[k]&prior[k] for k in older),"Overlap within prior samples")
    older={k:(older[k]|prior[k]) for k in older}
    newer=check(BASE,"chart_test96",96,src)
    overlap={k:len(older[k]&newer[k]) for k in older}
    require(not any(overlap.values()),"Old/fresh overlap")
    source_overlap={i for i,r in enumerate(src) if digest(r["image"]) in older["image_bytes"] or r["imgname"] in older["imgname"]}
    fresh_meta=json.loads((BASE/"chart_test96.lock.json").read_bytes())
    require(set(fresh_meta["excluded_source_rows"])==source_overlap and not source_overlap&newer["source_row"],"Alias leak")
    old_funcs=functions(OLD/"score_chart.py")
    new_funcs=functions(BASE/"score_r6chart.py")
    require(len(old_funcs)==4 and old_funcs==new_funcs,"Scoring semantics changed")
    print("PASS",len(source_overlap),"excluded rows, 96 new source images and questions, 48 + 48")
    print("Intersections",overlap)
    print("Four scoring core functions unchanged")
if __name__=="__main__":main()

