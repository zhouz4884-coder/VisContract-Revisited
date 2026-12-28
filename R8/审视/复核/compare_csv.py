"""Optional cross-check of independently generated audits against local main-path CSVs."""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import json
import math
import check_talk as a


def collect(path, keys):
    with path.open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    by={tuple(r[k]for k in keys):r for r in rows}
    assert len(by)==len(rows)
    return by


def run(tags, paired):
    stem = "audit_"+tags+("_paired"if paired else "")
    ours=collect(a.HERE/(stem+"_pages.csv"),["model","index","arm"])
    sizes=collect(a.HERE/(stem+"_bytes.csv"),["model","index","arm"])
    assert len(ours)==len(sizes)==len(tags)*96*15
    for tag in tags:
        theirs=collect(a.R/f"Talk{tag}_scores.csv",["tag","index","name"])
        costs=collect(a.R/f"Talk{tag}_costs.csv",["tag","index","name"])
        archive=a.result("Talk"+tag)["items"]
        assert len(theirs)==len(costs)==96*15
        mismatch=0
        for p,z in theirs.items():
            y=ours[p]
            assert y["image"]==z["image"]
            item=archive[int(p[1])]
            assert item["qids"]==[z["qid1"],z["qid2"]]
            controls=item["answers"]
            if "same_first_seq" in z:
                assert int(z["same_first_seq"])==int(
                    controls[p[2]]["first"]["y"]==controls["full"]["first"]["y"])
                assert int(y["same_history"])==int(z["same_first"])
                assert abs(float(y["U_fixed"])-float(z["u_fixed"]))<1e-9
            for k,l in (("first","first"),("own","own"),("fixed","fixed"),("reset","reset"),
                        ("U","u"),("U_reset","u_reset"),("effect","own_fixed"),("exact_output","same_second")):
                assert abs(float(y[k])-float(z[l]))<1.e-9, (p,k,l)
            assert 100*int(y["both"])==float(z["both"])
            for k in ("first","own","fixed","reset"):
                assert y["cut_"+k]==z["cut_"+k]
            mismatch+=int(y["same_history"]!=z["same_first"])
        for p,c in costs.items():
            q=sizes[p]
            assert ours[p]["image"]==c["image"] and int(q["total"])==int(c["bytes"])
            assert int(q["charge"])==int(c["charged"]) and q["raw"]==c["dense"]
            assert int(q["header"])+int(q["prefix"])==int(c["common"])
        print(tag,"scores",4*len(theirs),"costs",len(costs),"same text vs same output flags",mismatch)
        if paired:
            other=collect(a.R/f"Pair{tag}_scores.csv",["tag","index","name"])
            assert len(other)==4*96
            for p,d in other.items():
                y=ours[p]
                for k,l in (("U","old_u"),("pair_U","u"),("pair_own","own"),("pair_fixed","fixed"),
                            ("pair_effect","first_effect"),("same_history","same_text")):
                    assert abs(float(y[k])-float(d[l]))<1e-9,(p,k,l)
    if set(tags)==set(a.TAGS) and (a.R/"talk_intervals.csv").exists():
        raw=json.loads((a.HERE/(stem+".json")).read_bytes())
        table=collect(a.R/"talk_intervals.csv",["tag","metric","a","b"])
        for k in ("cal","qu33"):
            m=raw["summaries"][tags]["comparisons"][k]["U"]
            t=table[("all","u","qcredit",k)]
            for x,y in zip([m["delta"],*m["two_primary"]],[t["diff"],t["diff_family_lo"],t["diff_family_hi"]]):
                assert math.isclose(x,float(y),rel_tol=0,abs_tol=1.e-6)
        print("PASS all-model primary intervals")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tags",default="EM")
    p.add_argument("--paired",action="store_true")
    args=p.parse_args()
    run(args.tags,args.paired)

