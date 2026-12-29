"""Workstation-only scoring for a9path. Reads R8 public DocVQA references only off the model host."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import argparse,json,sys,hashlib,math,csv
import core9 as c

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"R8"/"Doc_dialog"))
import score_dialog as public

def resolve(name):
    path=Path(name)
    if not path.exists():
        path=ROOT/"results"/(path.name if path.suffix else path.name+".json")
    if path.is_dir():
        files=sorted(path.glob("i????.json"))
        assert [x.name for x in files]==[f"i{i:04d}.json"for i in range(len(files))]
        return dict(env=c.read(path/"env.json"),items=[c.read(x)for x in files])
    data=c.read(path)
    if "attestation" in data:
        def sig(x):
            return hashlib.sha256((json.dumps(x,ensure_ascii=False,indent=1)+"\n").encode()).hexdigest()
        assert sig(data["env"])==data["attestation"]["env"]
        assert [sig(x)for x in data["items"]]==data["attestation"]["items"]
    return data


@lru_cache(None)
def indices(n):
    return np.random.default_rng(6122811).integers(n,size=(50000,n))


def ci(arr,k=1):
    x=np.array(arr,float)
    assert x.ndim==1 and len(x)>0 and np.isfinite(x).all()
    vals=x[indices(len(x))].mean(1)
    v=np.quantile(vals,[.025,.975,.025/k,1-.025/k])
    return dict(mean=float(x.mean()),ci=v[:2].tolist(),adjusted=v[2:].tolist(),k=k,
                positive=int((x>1.e-7).sum()),negative=int((x< -1.e-7).sum()),
                median=float(np.median(x)),p95=float(np.quantile(x,.95)))


def strict_check(data):
    env=data["env"];items=data["items"]
    assert env["script"]==c.digest(ROOT/"a9path.py") and env["math"]==c.digest(ROOT/"a9math.py")
    if "locks" in env:
        assert env["locks"]==c.digest(ROOT/"a9locks.py")
    if "extension" in env:
        assert env["extension"]==c.digest(ROOT/"a9extra.py")
    assert env["split"]==c.digest(ROOT/"split.json") and env["base"]==c.digest(ROOT/"cal0.json")
    assert env["core"]==c.digest(ROOT/"core9.py")
    assert env["split_name"] in ("smoke","dev","stress")
    assert env["input_order"]==c.SPLIT[env["split_name"]]==[e["index"]for e in items]
    expected=c.read(ROOT.parent/"R8"/"Doc_dialog"/"dialog96.json")
    key=env["key"]
    ref=resolve(ROOT.parent/"R6"/"results"/("Price"+("Fix"if key=="B"else "")+key+".json"))
    assert env["origin"]==ref["attestation"]["env"] and env["prior"]==ref["env"]["prior"]
    old=ROOT.parent/"R8"
    bank=c.read(old/"results"/("Bank"+key+".json"))
    talk=c.read(old/"results"/("Talk"+key+".json"))
    assert bank["attestation"]["env"]==c.SPLIT["receipts"][key]["bank"]
    assert talk["attestation"]["env"]==c.SPLIT["receipts"][key]["talk"]
    assert env["engine"]==c.digest(old/"engine4.py") and env["dialog"]==c.digest(old/"dialog_io.py")
    for h in ("config","code","version","torch","weight_files","prior"):
        assert env[h]==bank["env"][h],("environment changed",h)
    assert len({a["src"]for a in items})==len(items)
    for row in items:
        i=row["index"];x=expected[i]
        b=bank["items"][i]
        actual=talk["items"][i]
        assert row["src"]==x["sha"] and row["qids"]==[h["id"]for h in x["qs"]]
        assert b["src"]==actual["src"]==row["src"] and b["qids"]==actual["qids"]==row["qids"]
        assert row["teacher"]==c.identity([actual["answers"]["full"][f]["y"]for f in ("first","own")])
        assert row["prefix_sha"]=={k:z["sha"]for k,z in b["storage"].items()}
        assert row["codebook"]==c.identity(b["config"]) and row["N"]==b["N"] and row["s"]==b["s"]
        assert row["start"]==row["s"]+row["N"]
        assert list(row["results"])==env["variants"]
        for case in row["results"].values():
            design=case["design"]
            if env["part"]=="A0":
                d=design["notes"]
                for kind,col in (("cal","f"),("qu33","three"),("qcredit","six")):
                    assert b["storage"][kind]["bytes"]==d["non_S_bytes"][kind]+d["S_bytes"][col]+d["common"]
                for kind in ("qu33","qcredit"):
                    lo,mid,hi=[d["non_S_bytes"][kind+t]for t in ("_lo","","_hi")]
                    assert lo<=mid<=hi and hi-lo<=min(env["prior"]["price"])
            if env["part"] in ("N","X","W"):
                assert design["notes"]["config"]==c.TABLES[env["part"]]
                assert design["notes"]["costs"]==[c.units(env["prior"]["price"],x)for x in c.TABLES[env["part"]]]
            assert design["source"]==env["prior"]["sources"]["global"][-1]
            assert design["target"]=={"B":24,"E":29,"N":24,"M":29}[key]
            assert design["readers"]==[u for u,y in enumerate(env["prior"]["owner"])if y==design["source"]]
            names=[v["name"]for v in design["arms"]]
            independent={v["name"]for v in design["arms"]if not v["follow"]}
            assert len(names)==len(set(names))
            for which,topic in enumerate(("first","fixed","own")):
                z=case[topic]
                if topic=="own" and not env["autonomous"]:
                    assert z is None
                    continue
                assert z["donor_check"] and z["common"]==(topic!="own")
                assert len(z["tops"])==len(names)==len(z["input_hash"])==len(z["fed_hash"])
                assert row["start"]+z["width"]+24<env["prior"]["window"]
                assert max(z["lengths"])<=z["width"] and min(z["lengths"])>0
                if topic!="own":
                    assert len(z["kl"])==len(names) and abs(z["kl"][0])<1.e-6
                    assert np.isfinite(z["kl"]).all() and min(z["kl"])>-.0001
                    assert all(x==row["fixed_histories"][which]for x in z["input_hash"])
                    assert max(z["trace"]["query_checks"].values(),default=0.)==0
                    expected_len=actual["answers"]["full"]["first" if topic=="first" else "own"]["length"]
                    assert set(z["lengths"])=={expected_len}
                else:
                    assert not z["kl"] and z["width"]==case["fixed"]["width"]
                for j,w in enumerate(design["arms"]):
                    if w["follow"]:
                        k=names.index(w["follow"])
                        assert z["input_hash"][j]==z["input_hash"][k] and z["fed_hash"][j]==z["fed_hash"][k]
                if z["generated"]:
                    assert set(z["answers"])==independent
                    for ans in z["answers"].values():
                        assert len(ans["ids"])<=24 and ans["eos"]==(len(ans["ids"])<24)
                    for a,b in design["equal"]:
                        if a in independent and b in independent:
                            assert z["answers"][a]==z["answers"][b]
                else:
                    assert not z["answers"] and z["steps"]==1
    return env


def mean_pair(first,second):
    return (float(first)+float(second))/2


def stats_for_page(row,version):
    trial=row["results"][version];one,two,own=[trial[k]for k in ("first","fixed","own")]
    design=trial["design"]
    names=[s["name"]for s in design["arms"]]
    visible=[s["name"]for s in design["arms"]if not s["follow"]]
    result=dict(index=row["index"],image=row["src"],version=version,seconds=trial["seconds"],peak=trial["peak"])
    arms={}
    for name in visible:
        j=names.index(name)
        val=dict(kl_first=one["kl"][j],kl_fixed=two["kl"][j])
        val["kl"]=mean_pair(val["kl_first"],val["kl_fixed"])
        for z,topic in [(one,"first"),(two,"fixed"),(own,"own")]:
            if z and z["generated"]:
                response=z["answers"][name]
                uid=row["qids"][int(topic!="first")]
                val[topic]=100*float(public.score_id(uid,response["text"]))
                val["cut_"+topic]=int(not response["eos"])
        if "own" in val:
            val["U"]=min(val["first"],val["own"])
            val["U_fixed"]=min(val["first"],val["fixed"])
            val["both"]=100*int(val["U"]==100)
        for topic in ("first","fixed"):
            info=trial[topic]["trace"]["reader"][j]
            val["dq_"+topic],val["dm_"+topic],val["mass_"+topic]=info
        arms[name]=val
    for z,topic in [(one,"first"),(two,"fixed")]:
        for k in ("direct_max","direct_rms","direct_bf16_max","conditional_max"):
            if k in z["trace"]:
                result[topic+"_"+k]=z["trace"][k]
    return result,arms


def paired_metrics(part,row,version):
    a,by=stats_for_page(row,version)
    run=row["results"][version]
    ds=run["design"]
    L=lambda k:by[k]["kl"]
    diff={}
    def contrast(name,base,arm):
        val={"kl_gain":L(base)-L(arm)}
        for k in ("U","first","fixed","own","both"):
            if k in by[base]:
                val[k]=by[arm][k]-by[base][k]
        diff[name]=val
    if part in ("A1","A2low"):
        a["G"]=L("fixKV")-L("fixQ")
        a["G_first"]=by["fixKV"]["kl_first"]-by["fixQ"]["kl_first"]
        a["G_fixed"]=by["fixKV"]["kl_fixed"]-by["fixQ"]["kl_fixed"]
        assert abs(a["G"]-mean_pair(a["G_first"],a["G_fixed"]))<1e-6
        for arm in by:
            if arm not in ("full","C","duplicate"):
                contrast(arm,"C",arm)
        contrast("same_vs_wrong","wrong","same")
        contrast("same_vs_depth","depth","same")
        contrast("fixQ_vs_sham","sham","fixQ")
        contrast("fixKV_vs_sham","sham","fixKV")
        # Additive gain interaction. Positive means stronger gain than the single interventions add to.
        for label,s,o,b in [("normal","same","other","fixQ"),("m","m_same","m_other","m_both")]:
            a[label+"_interaction_gain"]=L(s)+L(o)-L(b)-L("C")
            if "U"in by[b]:
                a[label+"_interaction_U"]=by[b]["U"]-by[s]["U"]-by[o]["U"]+by["C"]["U"]
        for order in ("forward","reverse"):
            for m in ("T","D","Q","twice_inner","error"):
                key=order+"_"+m
                fields=[run[t]["trace"]["identity"][order][m]for t in ("first","fixed")]
                a[key]=mean_pair(*fields)
            assert math.isclose(a[order+"_T"],a[order+"_D"]+a[order+"_Q"]+a[order+"_twice_inner"],rel_tol=1e-5,abs_tol=2e-5)
    elif part=="A0":
        for name,price in ds["notes"]["non_S_bytes"].items():
            for suffix,extra in ds["notes"]["S_bytes"].items():
                by[name+"_"+suffix]["paid_bytes"]=price+extra+ds["notes"]["common"]
        for suffix in ("f","six","three"):
            for typ in ("qu33","qcredit"):
                for method in ("cal",typ+"_lo",typ+"_hi"):
                    contrast(typ+"_"+suffix+"_vs_"+method,method+"_"+suffix,typ+"_"+suffix)
                contrast("lock_"+typ+"_"+suffix,"lock_cal_"+suffix,"lock_"+typ+"_"+suffix)
        for u,v in (("cal","qu33"),("cal","qcredit"),("qu33","qcredit")):
            for x,y in (("f","six"),("f","three"),("six","three")):
                def gap(prefix):
                    return L(prefix+v+"_"+y)-L(prefix+u+"_"+y)-L(prefix+v+"_"+x)+L(prefix+u+"_"+x)
                a[u+"_"+v+"_"+x+"_"+y]=gap("")
                a["locked_"+u+"_"+v+"_"+x+"_"+y]=gap("lock_")
    elif part=="A3":
        for arm in by:
            if arm not in ("full","cc"):
                contrast(arm,"cc",arm)
        a["same_source_gamma"]=L("both")-L("early")-L("current")+L("cc")
        for m in ("same_source_H2","early_D2","current_D2"):
            a[m]=mean_pair(*(run[t]["trace"][m]for t in ("first","fixed")))
    elif part in ("N","X","W"):
        for group,ids in ds["groups"].items():
            labels=[ds["arms"][i]["name"] for i in ids]
            assert all(k in by for k in labels)
            for t in ("first","fixed"):
                r=run[t]["tables"][group]
                assert r["identity_error"]<1e-8 and abs(r["gamma"]-r["G_KL"]-r["R"])<1.e-8
                for j,k in enumerate(labels):
                    assert abs(r["loss"][j]-by[k]["kl_"+t])<2.e-5
            for m in ("g0","g1","gamma","G_KL","R","additive_g1"):
                a[group+"_"+m]=mean_pair(*(run[t]["tables"][group][m]for t in ("first","fixed")))
            if "U" in by[labels[0]]:
                cost=[100-by[k]["U"]for k in labels]
                a[group+"_U_g0"]=cost[1]-cost[0]
                a[group+"_U_g1"]=cost[3]-cost[2]
                a[group+"_U_gamma"]=cost[3]-cost[2]-cost[1]+cost[0]
        for group in ds["groups"]:
            if group!="natural":
                for m in ("R","gamma","G_KL","g1"):
                    a["natural_minus_"+group+"_"+m]=a["natural_"+m]-a[group+"_"+m]
        for group in ("natural","early"):
            for k in ("difference","H","gap","cosine","orthogonal","arrival_00_01","arrival_10_11"):
                a["vector_"+group+"_"+k]=mean_pair(*(run[t]["trace"]["local"][group][k]for t in ("first","fixed")))
        if "remove" in ds["groups"] and "removed" in run["first"]["trace"]:
            for key in ("zero","remove","half","reverse","random","shuffle"):
                records=[run[t]["trace"]["removed"][key]for t in ("first","fixed")]
                a["outside_"+key]=mean_pair(*(s["outside_fraction"]for s in records))
                a["injection_"+key]=float(np.mean([s["injected_norm"]for s in records]))
                a["bfloat_injection_"+key]=float(np.mean([s["after_cast_norm"]for s in records]))
                assert max(v[k]for v in records for k in ("row","column","identity"))<.002
            a["alpha_clipped"]=sum(run[t]["trace"]["removed"]["alpha_norm"]["clipped"]for t in ("first","fixed"))
        if "autonomous_H" in run["first"]["trace"]:
            for phase in ("first","fixed","own"):
                trace=run[phase]["trace"]
                a["alpha_clipped_"+phase]=trace["alpha_clipped"]
                for name,detail in trace["autonomous_H"].items():
                    a[name+"_inject_"+phase]=float(np.mean(detail["actual"]))
                    a[name+"_cast_"+phase]=float(np.mean(detail["after_cast"]))
                    if name!="alpha_norm":
                        assert np.allclose(detail["requested"],detail["actual"],rtol=.002,atol=.0001)
    return a,by,diff

def aggregate(data):
    env=strict_check(data)
    pages=[];details=[];contrasts=[];out={}
    part=env["part"]
    for version in env["variants"]:
        per=[];arms=[];checks=[]
        for raw in data["items"]:
            a,b,d=paired_metrics(part,raw,version)
            per.append(a);arms.append(b);checks.append(d);pages.append(a)
            details.extend([dict(index=a["index"],image=a["image"],version=version,arm=k,**u)for k,u in b.items()])
            contrasts.extend([dict(index=a["index"],image=a["image"],version=version,contrast=k,**u)for k,u in d.items()])
        row=dict(n=len(per),seconds=sum(v["seconds"]for v in per),peak=max(v["peak"]for v in per))
        row["metrics"]={k:ci([v[k]for v in per],7 if part in ("N","W","X")else 6)
                        for k in per[0] if k not in ("index","image","version","seconds","peak")}
        row["arms"]={name:{k:float(np.mean([r[name][k]for r in arms])) for k in arms[0][name]} for name in arms[0]}
        row["contrasts"]={name:{k:ci([r[name][k]for r in checks],6)for k in checks[0][name]} for name in checks[0]}
        out[version]=row
    if part=="A1" and "qcredit" in out and "qu33"in out:
        by={label:[x for x in pages if x["version"]==label]for label in ("qcredit","qu33")}
        assert [x["image"]for x in by["qcredit"]]==[x["image"]for x in by["qu33"]]
        out["G_difference"]=ci([x["G"]-y["G"]for x,y in zip(by["qcredit"],by["qu33"])],6)
    return dict(tag=env["key"],part=part,split=env["split_name"],autonomous=env["autonomous"],
                every=env["every_step"],provenance=env["script"],data=out),pages,details,contrasts


def write_table(path,rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for x in rows for k in x))
    with path.open("x",encoding="utf8",newline="")as f:
        writer=csv.DictWriter(f,keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
    for name in args.names:
        obj=resolve(name)
        report,pages,arms,effects=aggregate(obj)
        print(name,report["part"],report["split"])
        for ver,row in report["data"].items():
            if ver=="G_difference":
                print("DeltaG",row)
                continue
            print(ver,row["n"],"time",round(row["seconds"],3),"peak",row["peak"])
            if report["part"] in ("A0","A1","A2low","A3"):
                print("kl/U", {k: (round(v["kl"],4),round(v["U"],2) if "U" in v else None)
                         for k,v in row["arms"].items()})
                if "G" in row["metrics"]:
                    print("G",row["metrics"]["G"])
            else:
                print({k:round(v["mean"],5) for k,v in row["metrics"].items()if
                  (k.endswith(("_R","_gamma","_g0","_g1"))and not k.startswith("natural_minus"))or k=="vector_natural_gap"})
        if args.out:
            base=args.out/Path(name).stem
            c.write(base.with_name(base.name+"_summary.json"),report)
            for suffix,rows in (("pages",pages),("answers",arms),("paired",effects)):
                write_table(base.with_name(base.name+"_"+suffix+".csv"),rows)


if __name__=="__main__":
    if not __debug__:raise RuntimeError('Enable assertions')
    main()
