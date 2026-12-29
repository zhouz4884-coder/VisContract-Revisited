"""R9 preregistered 1.50-bit B decision and byte estimates. No model execution.

python r9_design.py --repo /path/to/VisContract-Revisited --plans offline/calibration_plans.json --out NEW.json
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def draft_arms(plans):
    b=plans["B"]
    g=b["budget"]["1.5"]
    c=g["pairs"]["joint_rate"]
    assert b["center"]==14 and sum(b["weight"])==18 and g["cap"]==54
    assert all(v==([4,4] if i==14 else [2,2] if i in (9,13) else [1,1])
               for i,v in enumerate(c))
    out={}
    for x in (0,1):
        for h,kv in enumerate(([5,3],[3,5],[4,4])):
            a=list(c)
            if x:
                a[12],a[13]=a[13],a[12]
            a[14]=kv
            out[f"x{x}_v{h}"]=a
    out["K2V1"]=[[2,1] for _ in c]
    out["K1V2"]=[[1,2] for _ in c]
    for a in out.values():
        assert sum(w*sum(u) for w,u in zip(b["weight"],a))==g["cap"]
    return out


def byte_estimates(repo,plans):
    folder=repo/"R8"/"results"
    bank=json.loads((folder/"BankB.json").read_text(encoding="utf-8"))
    n={x["src"]:x["N"] for x in bank["items"]}
    # price is BF16 bytes per position in both tensors, not an element count.
    price=sum(plans["B"]["price"])
    assert price==sum(bank["env"]["prior"]["price"])==18432
    P=price//2
    assert all(x["storage"]["full"]["charge"]==x["N"]*price for x in bank["items"])
    qu33={x["src"]:x["storage"]["qu33"]["bytes"] for x in bank["items"]}
    data={}
    with (folder/"tiny_times.csv").open(encoding="utf-8",newline="") as fh:
        for row in csv.DictReader(fh):
            idx,name,count=row["image"],row["mode"],int(row["bytes"])
            assert idx in n
            assert data.setdefault(idx,{}).setdefault(name,count)==count
    assert len(data)==24
    assert all((qu33[i]-d["joint_rate"])*8==n[i]*P for i,d in data.items())
    projection=mean(d["projection"] for d in data.values())
    result={"B_pages":len(data),"KV_scalars_per_position":P,"projection_mean_bytes_measured":projection,
            "assumption":"Same fixed bytes and alignment as 2-bit R8 joint_rate. Ratio of means.",
            "net_rates":{}}
    for b in (2.,1.5,1.25):
        total=mean(d["joint_rate"]-(2.-b)*n[i]*P/8 for i,d in data.items())
        result["net_rates"][str(b)]={"source":"R8 measured" if b==2. else "projection only",
                                   "mean_bytes":total,"saving_ratio":1-total/projection}
        print(f"B net {b:.2f}, mean bytes {total:.2f}, vs projection {100*(1-total/projection):.2f}% saved")
    return result


def compare_loss(l00,l01,l10,l11):
    """Row is x, column is v. Use independent parent-level means, not winners per page.
    Return true signed gaps for x1 minus x0, interaction, and mean regret of the
    best common decision relative to the two within-column best decisions.
    """
    if not all(math.isfinite(v) for v in (l00,l01,l10,l11)):
        raise ValueError("nonfinite loss")
    g0,g1=l10-l00,l11-l01
    regret=min(max(0.,-g0)+max(0.,-g1),max(0.,g0)+max(0.,g1))/2.
    return g0,g1,g1-g0,regret


def run(repo,plansfile,out):
    assert compare_loss(5,1,2,3)==(-3,2,5,1.)
    assert compare_loss(1,1,2,3)==(1,2,1,0.)
    plans=json.loads(plansfile.read_text(encoding="utf-8"))
    for name,record in plans.items():
        raw=(repo/"R8"/"results"/f"Low{name}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==record["sha256"]
    arms=draft_arms(plans)
    result={"status":"Prospective. Net bit accounting only. Measure actual file size on GPU host.",
            "tag":"B","net_bits":1.5,"cap":54,"primary":["x0_v0","x0_v1","x1_v0","x1_v1"],
            "pairs":arms,"B_storage":byte_estimates(repo,plans)}
    with out.open("x",encoding="utf-8") as fh:
        fh.write(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print("PASS: B full-position payload units all 54. Regret examples checked. 1.5/1.25 sizes estimated.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("repo","plans","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    args=ap.parse_args()
    run(args.repo,args.plans,args.out)
