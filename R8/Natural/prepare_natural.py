"""Freeze 64 native VisDial rounds. Input archive has no target answers or future questions."""
from fetch_source import HERE, SRC, P182, EXPECTED, confirmed, digest, check
from pathlib import Path
from collections import Counter,defaultdict
import json,io,zipfile,re,struct
from PIL import Image

PLAN_SHA="9a4aa7804c0dbded418ad091cb613096cf1aac675beff3486095dbd67a2c0d3c"
def read(path):return json.loads(path.read_bytes())
def encode(t):return (json.dumps(t,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode()
def store(name,blob):
    p=HERE/name
    if p.exists():check(p.read_bytes()==blob,"Existing artifact mismatch "+name)
    else:
        with p.open("xb") as f:f.write(blob)
    print(name,len(blob),digest(blob))

def collect():
    plan=read(HERE/"plan.json")
    check(digest((HERE/"plan.json").read_bytes())==PLAN_SHA,"Plan changed")
    for name in EXPECTED:check(confirmed(name),"Missing source "+name)
    with zipfile.ZipFile(SRC/"dialogs.zip") as z:data=json.loads(z.read("visdial_1.0_val.json"))["data"]
    Q,A=data["questions"],data["answers"]
    raw={o["image_id"]:o for o in data["dialogs"]}
    dense={d["image_id"]:d for d in read(SRC/"dense.json")}
    check(len(raw)==len(dense)==2064 and raw.keys()==dense.keys(),"Wrong split")
    old=set(read(P182/"manifest.json")["selected_images"])|set(plan["excluded_previous"]["p192_images"])
    check(len(old)==36 and old<=raw.keys(),"Unexpected pilot IDs")
    assigned={n:g for g,ids in plan["review_included"].items() for n in ids}
    excluded={n:g for g,ids in plan["review_excluded"].items() for n in ids}
    check(not assigned.keys()&excluded.keys(),"Overlapping decisions")
    kept=defaultdict(list)
    reviewed=set()
    counts=Counter()
    rank=lambda purpose,n:digest(f"{plan['selection_version']}|{purpose}|{n}".encode())
    for n,d in dense.items():
        r=d["round_id"]
        if n in old or r not in plan["round_ids"]:continue
        counts["after_old_round"]+=1
        session=raw[n]
        check(len(session["dialog"])==10,"Bad session")
        target=session["dialog"][r-1]
        q=Q[target["question"]]
        if not re.search(plan["required_question_mention"],q,re.I):continue
        counts["lexical"]+=1
        ans=A[target["answer"]]
        label=re.match(plan["required_original_prefix"],ans.strip().lower())
        if not label:continue
        counts["binary_prefix"]+=1
        opt=[A[j] for j in target["answer_options"]]
        rel=d["gt_relevance"]
        gt=target["gt_index"]
        check(len(opt)==len(rel)==100 and opt[gt]==ans,"Answer misaligned")
        y=label.group(1)
        if 'yes' not in opt or 'no' not in opt:continue
        positive=rel[opt.index(y)]
        negative=rel[opt.index('no' if y=='yes' else 'yes')]
        if rel[gt]<plan["minimum_original_relevance"] or positive<plan["minimum_binary_relevance"] or negative>plan["maximum_opposite_relevance"]:continue
        reviewed.add(n)
        counts["reviewed"]+=1
        if n in excluded:continue
        g=assigned[n]
        counts["eligible"]+=1
        kept[(g,y)].append(( -min(rel[gt],positive),negative,rank("select",n),n))
    check(reviewed==set(assigned)|set(excluded),"Review identity changed")
    chosen=[]
    for g,quota in plan["quotas"].items():
        for y,count in quota.items():
            candidates=sorted(kept[(g,y)])
            check(len(candidates)>=count,"Quota not met")
            chosen.extend([(r[-1],y,g)for r in candidates[:count]])
    chosen.sort(key=lambda x:rank("order",x[0]))
    check(len(chosen)==64 and len(set(n for n,_,_ in chosen))==64,"Fixed selection wrong")
    return Q,A,raw,dense,plan,chosen,dict(counts)

def main():
    Q,A,raw,dense,plan,chosen,counts=collect()
    rows=[];internal=[];refs={};audit=[];options={}
    buf=io.BytesIO()
    with zipfile.ZipFile(SRC/"images.zip") as images,zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_STORED) as out:
        for idx,(n,y,g) in enumerate(chosen):
            image_id=str(n)
            original=f"VisualDialog_val2018/VisualDialog_val2018_{n:012d}.jpg"
            blob=images.read(original)
            with Image.open(io.BytesIO(blob)) as im:
                check(im.format=="JPEG","Unexpected format")
                size=im.size
                px=digest(struct.pack(">II",*size)+im.convert("RGB").tobytes())
            out.writestr(zipfile.ZipInfo(image_id+".jpg"),blob)
            d=dense[n]
            r=d["round_id"]
            ref=raw[n]
            history=[dict(round_id=i+1,q=Q[turn["question"]],a=A[turn["answer"]])for i,turn in enumerate(ref["dialog"][:r-1])]
            t=ref["dialog"][r-1]
            q=Q[t["question"]]
            key=f"visdial:val:{n}:r{r:02d}"
            simple=[dict(id=key,q=q)]
            detail=[dict(id=key,q=q,round_id=r,history=history,caption=ref["caption"])]
            internal.append(dict(id=image_id,sha=digest(blob),qs=simple))
            rows.append(dict(index=idx,id=image_id,sha=digest(blob),qs=detail))
            opt=[A[z]for z in t["answer_options"]]
            options[key]=opt
            refs[key]=dict(binary=y,original=A[t["answer"]],gt_index=t["gt_index"],relevance=d["gt_relevance"],
                    yes_index=opt.index("yes"),no_index=opt.index("no"))
            audit.append(dict(id=image_id,qid=key,round_id=r,marker=g,original=original,sha=digest(blob),pixels=px,
                    size=size,possible_text_hint=plan["possible_text_hint"].get(str(n)),ambiguous=n in plan["ambiguous_reference"]))
        out.writestr(zipfile.ZipInfo("index.json"),encode(internal))
    for attr in ("id","qid","sha","pixels"):
        check(len({x[attr] for x in audit})==64,"Duplicate "+attr)
    check(Counter(r["binary"]for r in refs.values())==dict(yes=32,no=32),"Imbalance")
    store("natural64.zip",buf.getvalue())
    store("natural64.json",encode(rows))
    store("natural64.audit.json",encode(dict(plan=PLAN_SHA,source=EXPECTED,counts=counts,selected=audit)))
    store("natural64.options.json",encode(options))
    store("natural64.labels.json",encode(refs))
    print(counts)
    print(Counter(r['round_id']for r in audit),Counter(x['marker'] for x in audit))
    print("hint",sum(bool(x['possible_text_hint'])for x in audit),"ambiguous",sum(x['ambiguous'] for x in audit))
    print("original literal",sum(x['original']in ['yes','no']for x in refs.values()))
    print("matched relevance",Counter(x['relevance'][x[x['binary']+'_index']]for x in refs.values()))
if __name__=="__main__":main()

