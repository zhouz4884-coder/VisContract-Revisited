"""Independent diagnostics for the first B/N drift experiment. Read-only, score raw output text.
Run in R8 via python -B Drift/diagnose.py. No model, GPU or fit parameter selection.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P.parent/"R6/Doc_test"))
import score_r6doc as doc

DIGEST = {"B":"d09c48c900b13d422a80635a17d1ae4420d25caa3c0bf6b2c716f0059e569c59",
          "N":"b351749eb0d0a63f425e2d1f1cf7e976146e62e22cc75ce6f37beaa3a84232ac"}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def record(x):
    return sha((json.dumps(x,ensure_ascii=False,indent=1)+"\n").encode())


def paired(x):
    x = np.asarray(x, float)
    ix = np.random.default_rng(6122811).integers(len(x), size=(50000,len(x)))
    lo,hi = np.quantile(x[ix].mean(1),[.025,.975])
    return {"n":len(x),"mean":float(x.mean()),"lo":float(lo),"hi":float(hi),
            "positive":int((x>1e-7).sum()),"negative":int((x< -1e-7).sum())}


def run(key):
    data = (P/"results"/f"Drift{key}.json").read_bytes()
    assert sha(data)==DIGEST[key]
    pack = json.loads(data)
    env,rows = pack["env"],pack["items"]
    att = pack["attestation"]
    assert record(env)==att["env"] and [record(x) for x in rows]==att["items"]
    assert sha((P/"Drift/probe.py").read_bytes())==env["script"]
    pos = json.loads((P.parent/"R7/results"/f"Pos{key}.json").read_bytes())
    old = [x for x in pos["items"] if x["task"]=="doc"]
    for k in ("prior","version","torch","code","weight_files","config"):
        assert pos["env"][k]==env[k]
    assert len(old)==len(rows)==96
    for i,(x,y) in enumerate(zip(rows,old)):
        assert all(x[k]==y[k] for k in ("src","index","qid","inputs"))
        assert x["rows"]==y["rows"]["cal"] and x["prior_rows"]==y["rows"]["last"]
        assert x["order"]==y["ordering"]["div"]
        assert x["rows"][env["source"]]==x["inputs"]["n"]
        assert doc.index()[i]["sha"]==x["src"] and doc.index()[i]["qs"][0]["id"]==x["qid"]
        assert x["answers"]["joint"]==x["answers"]["joint_fp"]
    def score(records,arm):
        return np.array([100*doc.score_id(x["qid"],x["answers"][arm]["text"])for x in records])
    Y = {a:score(rows,a)for a in env["report"]}
    kl = {a:np.array([np.mean(x["forced"]["kl"][a])for x in rows]) for a in env["report"]}
    with (P/"results/DriftAudit"/f"Drift{key}_scores.csv").open(encoding="utf8")as f:
        audit = list(csv.DictReader(f))
    for i,x in enumerate(rows):
        assert audit[i]["qid"]==x["qid"]
        for a in Y:
            assert abs(Y[a][i]-float(audit[i][a])) < 1e-8
            assert abs(kl[a][i]-float(audit[i]["kl_"+a])) < 1e-8
    suffix = np.array([x["inputs"]["length"]-x["inputs"]["end"] for x in rows])
    teacher = np.array([x["forced"]["steps"]for x in rows])
    hit = np.array([x["forced"]["teacher_top"] for x in rows])
    agree = np.array([x["native"] is None or x["native"]==x["answers"]["full"]for x in rows])
    ends = np.array([all(x["answers"][a]["eos"] for a in ("fit","joint")) for x in rows])
    check = (suffix!=33)&(suffix+teacher-1!=33)&hit&agree&ends
    sources = np.array([[[x["forced"]["readers"][str(r)][k]for k in env["drift"]]
                         for r in env["consumers"]]for x in rows])
    def metric(k,m):
        return sources[:,:,env["drift"].index(k),env["metrics"].index(m)]
    for name in ("fit","writer","mean","temp","negative"):
        assert np.array_equal(metric(name,"q_mse")[:,0],metric("joint","q_mse")[:,0])
    def mse(arm):
        return metric(arm,"score_mse")[:,0]
    # Symmetric idealization only. BF16 has separately rounded plus and minus keys.
    c = mse("joint")
    linear = (mse("fit")-mse("negative")) / 2
    quadratic = (mse("fit")+mse("negative")) / 2 - c
    assert np.all(quadratic>0)
    t = -linear.mean()/(2*quadratic.mean())
    t_i = np.clip(-linear/(2*quadratic),0,1)
    harm = Y["fit"] < Y["joint"]-1e-7
    dense_rescue = (Y["full"]==100)&(Y["joint"]==0)
    out = dict(checked_native=int(sum(x["native"] is not None for x in rows)),
               native_miss=np.flatnonzero(~agree).tolist(),teacher_miss=np.flatnonzero(~hit).tolist(),
               suffix33=int(sum(suffix==33)), teacher33=int(sum(suffix+teacher-1==33)),
               n_teacher_cal=sum(x["steps"] for x in env["calibration"]["pages"]),
               same_R7_joint_outputs=sum(x["answers"]["joint"]==y["answers"]["div_cal"] for x,y in zip(rows,old)),
               same_R7_joint_scores=int(np.isclose(Y["joint"],score(old,"div_cal")).sum()),
               fit_vs_R7_joint=paired(Y["fit"]-score(old,"div_cal")),
               score={k:float(v.mean())for k,v in Y.items()},
               deltas={},metric_delta={},first_reader={},
               strict_zero=int(sum(dense_rescue)),fit_to_full=int(sum(dense_rescue&(Y["fit"]==100))),
               oracle_m_to_full=int(sum(dense_rescue&(Y["oracle_m"]==100))),
               losses_with_worse_kl=int(sum(harm&(kl["fit"]>kl["joint"]))),
               full_and_joint_perfect_then_harmed=int(sum(harm&(Y["joint"]==100)&(Y["full"]==100))))
    for a,b in (("fit","joint"),("negative","joint"),("mean","joint"),("temp","joint"),
                ("writer","joint"),("oracle_q","joint"),("oracle_m","joint_fp"),("joint_fp","joint")):
        change=Y[a]-Y[b]
        out["deltas"][a+"-"+b]=dict(full=paired(change),sensitivity=paired(change[check]),
                                  teacher_kl_change=paired(kl[a]-kl[b]))
    for col in env["metrics"]:
        out["metric_delta"][col]=paired((metric("fit",col)-metric("joint",col)).mean(1))
    out["first_reader"] = dict(layer=env["source"],mse={k:float(mse(k).mean())for k in env["drift"]},
        slope=paired(linear),curvature=paired(quadratic),mse_fit_minus_joint=paired(mse("fit")-c),
        slope_surrogate_cosine=float(-linear.mean()/(2*np.sqrt(c.mean()*quadratic.mean()))),
        stationary=float(t),mse_stationary=float((c+t*linear+t*t*quadratic).mean()),
        fractional_reduction=float(linear.mean()**2/(4*c.mean()*quadratic.mean())),
        fractional_reduction_per_item=float(-(t_i*linear+t_i**2*quadratic).mean()/c.mean()))
    # Exact hindsight ceilings for switches restricted to already generated outputs.
    # Include joint in every menu. Never use these choices as label-free decisions.
    menus = dict(rank8=["fit"], simple=["mean","temp"],
                 all_key_changes=["fit","negative","temp","writer","mean"],
                 last_only=["last"], all_plus_last=["fit","negative","temp","writer","mean","last"])
    out["switch_ceiling"] = {}
    for label,names in menus.items():
        best = np.stack([Y[n] for n in ["joint"]+names]).max(0)
        gain = best-Y["joint"]
        out["switch_ceiling"][label] = dict(options=["joint"]+names, gain=float(gain.mean()),
            improved=int(sum(gain>1e-7)), exact_rescues_from_zero=int(sum((Y["joint"]==0)&(best==100))))
    for arm in ("fit","negative","temp","mean","writer","oracle_q","oracle_m"):
        base = "joint_fp" if arm=="oracle_m" else "joint"
        d = Y[arm]-Y[base]
        loo = (d.sum()-d)/(len(rows)-1)
        out["deltas"][arm+"-"+base].update(positive_part=float(np.maximum(d,0).mean()),
            negative_part=float(np.minimum(d,0).mean()), evaluation_loo_range=[float(loo.min()),float(loo.max())])
    dk = kl["joint"]-kl["fit"]
    out["teacher_kl_effect"] = dict(sum=float(dk.sum()), largest_two_sum=float(np.sort(dk)[-2:].sum()),
                                     without_two_largest_mean=float(np.sort(dk)[:-2].mean()))
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps({key:run(key) for key in "BN"},indent=1,allow_nan=False))
