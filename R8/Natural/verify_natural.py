"""Read-only consistency check. No downloads and no model queries. All outputs are aggregate counts."""
import zipfile,json,hashlib,io,struct,re,math
from collections import Counter
from pathlib import Path
from statistics import median,mean
from PIL import Image
from score_natural import evaluate,ids,label_id,score_id,ranking_id
from natural_prompt import prompt,readrows
BASE=Path(__file__).resolve().parent
SOURCE=BASE/"source_local"
def require(c,msg):
    if not c:raise ValueError(msg)
def sha(a):return hashlib.sha256(a).hexdigest()
def main():
    plan=json.loads((BASE/"plan.json").read_bytes())
    audit=json.loads((BASE/"natural64.audit.json").read_bytes())
    require(sha((BASE/"plan.json").read_bytes())==audit["plan"],"Plan not pinned")
    for filename,expected in audit["source"].items():
        with (SOURCE/filename).open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==expected,"Source error")
    with zipfile.ZipFile(SOURCE/"dialogs.zip")as z:
        source=json.loads(z.read("visdial_1.0_val.json"))["data"]
    annot=json.loads((SOURCE/"dense.json").read_bytes())
    all_dialogs={str(x["image_id"]):x for x in source["dialogs"]}
    all_dense={str(x["image_id"]):x for x in annot}
    require(len(all_dialogs)==2064==len(all_dense),"Incomplete source")
    old=BASE.parents[2]/plan["excluded_previous"]["pilot_manifest"]
    avoid=set(json.loads(old.read_bytes())["selected_images"])|set(plan["excluded_previous"]["p192_images"])
    lab=json.loads((BASE/"natural64.labels.json").read_bytes())
    opt=json.loads((BASE/"natural64.options.json").read_bytes())
    rows=readrows()
    keys=ids()
    expected_ids=[r["id"]for r in rows]
    require(len(rows)==len(lab)==len(set(expected_ids))==len(set(keys))==64,"ID collisions or omissions")
    require(not set(map(int,expected_ids))&avoid,"Known pilot overlap")
    require(sorted(lab)==sorted(opt)==sorted(keys),"Missing labels or candidate lists")
    pixels=set()
    rawhash=set()
    prior_copy={}
    last_label_count=0
    with zipfile.ZipFile(BASE/"natural64.zip") as z,zipfile.ZipFile(SOURCE/"images.zip") as u:
        require(z.testzip() is None and sorted(z.namelist())==sorted([x+".jpg"for x in expected_ids]+["index.json"]),"Bad ZIP")
        minimal=json.loads(z.read("index.json"))
        require(len(minimal)==64,"Wrong index")
        for idx,row in enumerate(rows):
            require(set(row)=={"index","id","sha","qs"} and row["index"]==idx and len(row["qs"])==1,"Unexpected row")
            key=keys[idx]; iid=row["id"]; turn=row["qs"][0]
            true=all_dialogs[iid]; dense=all_dense[iid]; r=dense["round_id"]
            require(2<=r<=6 and key==f"visdial:val:{iid}:r{r:02d}","Wrong round")
            img=z.read(iid+".jpg")
            require(img==u.read(f"VisualDialog_val2018/VisualDialog_val2018_{int(iid):012d}.jpg") and sha(img)==row["sha"],"Image mismatch")
            rawhash.add(sha(img))
            with Image.open(io.BytesIO(img)) as im:
                sig=sha(struct.pack(">II",*im.size)+im.convert("RGB").tobytes())
                require(im.format=="JPEG" and sig==audit["selected"][idx]["pixels"],"Pixel mismatch")
                pixels.add(sig)
            def qa(j):
                v=true["dialog"][j]
                return source["questions"][v["question"]],source["answers"][v["answer"]]
            q,answer=qa(r-1)
            hist=[{"round_id":j+1,"q":qa(j)[0],"a":qa(j)[1]}for j in range(r-1)]
            require(turn=={"id":key,"q":q,"round_id":r,"history":hist,"caption":true["caption"]},"History modified or contains a non-past turn")
            require(minimal[idx]==dict(id=iid,sha=row["sha"],qs=[dict(id=key,q=q)]),"Extra text or scores in ZIP")
            require(prompt(turn,"full")==prompt(turn,"blind"),"Blind text mismatch")
            require(len(prompt(turn,"full").split())<=101,"Length drift")
            gt=true["dialog"][r-1]["gt_index"]
            refs=lab[key]
            original=[source["answers"][i]for i in true["dialog"][r-1]["answer_options"]]
            require(opt[key]==original and refs["original"]==answer==original[gt] and refs["gt_index"]==gt,"Target mismatch")
            require(refs["relevance"]==dense["gt_relevance"],"Dense mismatch")
            expected=re.match(r"^(yes|no)\b",answer.strip().lower()).group(1)
            opposite="no" if expected=="yes" else "yes"
            relevance=refs["relevance"]
            require(label_id(key)==expected and original.count(expected)==original.count(opposite)==1,"Binary alignment")
            require(min(relevance[gt],relevance[original.index(expected)])>=.6 and relevance[original.index(opposite)]<=.2,"Binary quality")
            prior=[re.match(r"^(yes|no)\b",t["a"].strip().lower()) for t in hist]
            prior=[v.group(1) for v in prior if v]
            prior_copy[key]=prior[-1] if prior else "no"
            last_label_count+=bool(prior)
    require(len(pixels)==len(rawhash)==64,"Repeated image")
    groups=Counter(x["marker"] for x in audit["selected"])
    print("PASS source, isolation, all 64 unique images and history lengths, labels and dense alignment")
    print("rounds",dict(Counter(x["round_id"] for x in audit["selected"])))
    print("groups",dict(groups))
    print("history turns",sum(len(r["qs"][0]["history"])for r in rows))
    print("previous yes/no available",last_label_count,"copy previous or no",evaluate(prior_copy)["all"])
    print("strata",evaluate({k:"yes" for k in keys}))
    print("relevance",dict(Counter(r["relevance"][r["gt_index"]] for r in lab.values())))
    print("opposite",dict(Counter(r["relevance"][r["no_index" if r["binary"]=="yes"else"yes_index"]]for r in lab.values())))
    print("dense K",min(sum(t>0 for t in r["relevance"]) for r in lab.values()),max(sum(t>0 for t in r["relevance"])for r in lab.values()))
    print("yes_first",sum(lab[k]['binary']=='yes' for k in keys[:32]))
if __name__=="__main__":main()

