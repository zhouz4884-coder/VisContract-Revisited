"""Offline-only R8 drift evaluation. Uses pinned local DocVQA references. No refitting.
Accept an extracted pack.py bundle in R8/results or a directory with env.json and i*.json.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
R6 = P.parent / "R6"
sys.path[:0] = [str(P), str(R6/"Doc_test")]
import score_r6doc as doc
import position_plan
import prior

ARMS = ("full","joint","fit","temp","mean","writer","negative","last","oracle_q","oracle_m","joint_fp")
METRICS = ("q_mse","score_mse","visual_kl","m_mse","alpha_mae")
PAIRS = [("fit","joint"),("fit","temp"),("fit","mean"),("fit","writer"),("fit","negative"),
         ("fit","last"),("full","joint"),("oracle_q","joint"),("oracle_m","joint_fp"),
         ("joint_fp","joint"),("temp","joint"),("mean","joint"),("writer","joint")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unpack(p):
    if p.is_dir():
        files=sorted(p.glob("i????.json"))
        assert [t.name for t in files] == [f"i{i:04d}.json" for i in range(len(files))]
        return dict(env=json.loads((p/"env.json").read_bytes()),items=[json.loads(t.read_bytes()) for t in files])
    if not p.is_file():
        p = P / "results" / (p.name if p.suffix else p.name+".json")
    data=json.loads(p.read_bytes())
    if "attestation" in data:
        def digest(x):
            return hashlib.sha256((json.dumps(x,ensure_ascii=False,indent=1)+"\n").encode()).hexdigest()
        assert digest(data["env"])==data["attestation"]["env"]
        assert [digest(v) for v in data["items"]]==data["attestation"]["items"]
    return data


def validate(env):
    key=env["key"]
    assert key in ("N","M","B","E")
    f=R6/"results"/("Price"+("Fix" if key=="B" else "")+key+".json")
    earlier=json.loads(f.read_bytes())
    hist=earlier["env"]
    assert env["origin"]==earlier["attestation"]["env"]
    assert env["prior"]==hist["prior"]==prior.plan(key)
    assert env["script"]==sha(HERE/"probe.py") and env["engine"]==sha(P/"engine4.py")
    for k,name in [("solver","tight_plan.py"),("position_plan","position_plan.py"),("visual","visual.py")]:
        assert env[k]==sha(P/name),name
    assert env["files"] == {"doc_test96.zip":doc.SHA_ZIP,"doc_test96.json":doc.SHA_Q,
                             "../R5/doc_ring96.zip":hist["calset"],"../R5/doc_ring96.json":hist["questions"]}
    assert env["rank"]==8 and env["shrink"]==.10
    assert tuple(env["report"])==ARMS and tuple(env["metrics"])==METRICS
    assert env["oracle_guides"]=={"guide_q":"oracle_q","guide_m":"oracle_m"}
    assert env["source"]==env["prior"]["sources"]["global"][-1]
    assert env["consumers"]==[i for i,s in enumerate(env["prior"]["owner"])if s==env["source"]]
    assert env["config"]==hist["config"] and env["weight_files"]==hist["weight_files"]
    cal=env["calibration"]
    assert len(cal["pages"])==len(hist["cal"])==12
    for x,y in zip(cal["pages"],hist["cal"]):
        assert x["src"]==y["src"] and x["qid"]==y["qid"] and 1<=x["steps"]<=4
        rows,fee=position_plan.layouts(env["prior"],hist["policy"]["measures"],x["N"])
        assert rows["cal"]==x["cal"] and fee==x["fee"]
    assert len({p["src"] for p in cal["pages"]})==12
    return hist


def analyze(data):
    env=data["env"]
    history=validate(env)
    rule=env["prior"]
    sources={p["src"]for p in history["cal"]}
    assert len(data["items"])==env["count"] and 1<=env["count"]<=96
    pages,reader_rows=[],[]
    for i,item in enumerate(data["items"]):
        ident=doc.index()[i]
        assert item["index"]==i and ident["sha"]==item["src"] and item["src"] not in sources
        sources.add(item["src"])
        assert item["qid"]==ident["qs"][0]["id"]
        inputs=item["inputs"]
        n=inputs["n"]
        assert inputs["m"]==(n+15)//16 and 0<inputs["length"]-inputs["end"]<65
        assert inputs["length"]+24<rule["window"]
        assert inputs["shared_controls"]==rule["shared"]*2
        assert sorted(item["order"])==list(range(n))
        rows,fee=position_plan.layouts(rule,history["policy"]["measures"],n)
        assert item["rows"]==rows["cal"] and item["prior_rows"]==rows["last"] and item["fee"]==fee
        assert item["rows"][env["source"]]==n
        assert item["duplicate"] and item["repeat"]==(i==0)
        assert (item["native"] is not None)==(i%12==0)
        outputs=item["answers"]
        ctrl=item["forced"]
        assert set(outputs)==set(item["first"])==set(ctrl["kl"])==set(ARMS)
        assert 1<=ctrl["steps"]<=4 and len(ctrl["readers"])==len(env["consumers"])
        record=dict(key=env["key"],index=i,image=item["src"],qid=item["qid"],N=n,vision_bytes=fee,
                    native=int(item["native"]==outputs["full"]) if item["native"] else "",
                    teacher_top=int(ctrl["teacher_top"]),steps=ctrl["steps"])
        for arm in ARMS:
            y=outputs[arm]
            assert y["eos"]==(len(y["ids"])<24) and len(ctrl["kl"][arm])==ctrl["steps"]
            record[arm]=100*doc.score_id(item["qid"],y["text"])
            record["trunc_"+arm]=int(not y["eos"])
            record["kl_"+arm]=float(np.mean(ctrl["kl"][arm]))
            record["first_"+arm]=float(item["first"][arm])
            assert np.isfinite(record["kl_"+arm]) and np.isfinite(record["first_"+arm])
        assert record["kl_full"]<1.e-5 and record["first_full"]<1.e-5
        pages.append(record)
        for reader in env["consumers"]:
            d=ctrl["readers"][str(reader)]
            assert set(d)==set(env["drift"])
            for name,values in d.items():
                assert len(values)==len(METRICS) and np.isfinite(values).all()
                reader_rows.append(dict(index=i,layer=reader,arm=name,**dict(zip(METRICS,values))))
    count=len(pages)
    def column(k):
        return np.asarray([p[k] for p in pages],float)
    rng=np.random.default_rng(6122811)
    draws=rng.integers(count,size=(50000,count))
    def paired(v):
        low,high=np.quantile(v[draws].mean(1),[.025,.975])
        return dict(mean=float(v.mean()),lo=float(low),hi=float(high),
                    up=int((v>1.e-7).sum()),down=int((v< -1.e-7).sum()))
    effects={}
    for a,b in PAIRS:
        v=column(a)-column(b)
        effects[a+"-"+b]=dict(anls=paired(v),kl_improvement=paired(column("kl_"+b)-column("kl_"+a)))
    aggs={}
    for layer in env["consumers"]:
        aggs[str(layer)]={}
        for name in env["drift"]:
            rec=[r for r in reader_rows if r["layer"]==layer and r["arm"]==name]
            assert len(rec)==count
            aggs[str(layer)][name]={k:float(np.mean([v[k]for v in rec]))for k in METRICS}
    checks=[x["native"]for x in pages if x["native"]!=""]
    summary=dict(tag=env["key"],pages=count,calibration=env["calibration"]["fit_sha"],
                 native_match=sum(checks),native_checks=len(checks),teacher_top=int(column("teacher_top").sum()),
                 source=env["source"],coefficient_bytes=env["calibration"]["coefficient_bytes"],
                 anls={k:float(column(k).mean()) for k in ARMS},
                 trunc={k:int(column("trunc_"+k).sum()) for k in ARMS},
                 paired=effects,readers=aggs,script=env["script"],protocol="development; pointwise paired CIs")
    return summary,pages,reader_rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+",type=Path)
    ap.add_argument("--out",type=Path,help="Optional new destination for summary JSON and per-item CSV")
    args=ap.parse_args()
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
    for run in args.runs:
        summary,pages,readers=analyze(unpack(run))
        print(run,summary["pages"],"native",summary["native_match"],summary["native_checks"])
        print({k:round(v,3)for k,v in summary["anls"].items()})
        for k,v in summary["paired"].items():
            s=v["anls"]
            print(k,*(round(s[j],3) for j in ["mean","lo","hi"]),s["up"],s["down"])
        if args.out:
            with (args.out/(run.stem+"_summary.json")).open("x",encoding="utf8")as f:
                json.dump(summary,f,indent=1,allow_nan=False)
            for label,records in [("scores",pages),("readers",readers)]:
                with (args.out/(run.stem+"_"+label+".csv")).open("x",encoding="utf8",newline="")as f:
                    out=csv.DictWriter(f,fieldnames=list(records[0]))
                    out.writeheader()
                    out.writerows(records)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for auditing")
    main()
