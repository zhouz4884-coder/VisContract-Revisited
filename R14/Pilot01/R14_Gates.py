"""R14-Pilot CPU helpers, Python >=3.10, NumPy. Self-test without arguments.
--cal file.json: only pass sanitized, paired, held-out CAL summaries specified in Goal.md.
--family contrasts.json: one collection of already oriented 48-parent DEV contrast vectors.
No model access, scoring, lock writing or decision about publication. Do not call on labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

MODELS = ("B", "Q")
ROUTES = ("ADDR", "COST", "BOTH", "ENERGY")
CAND = dict(zip(ROUTES, ("dF", "SF", "FF", "eF")))
BASE = ("raw", "half", "full", "layer", "head")
DIRECT = ("dK", "dKN", "dS", "dP", "dM")
CELL = ("SS", "SF", "FS", "FF", "SP", "SM", "FP", "FM", "PF", "MF")
ENERGY = ("eK", "eS", "eP", "eM", "eF")
PRE = ("raw", "full") + DIRECT
REQUIRED = {
    "ADDR": BASE+DIRECT,
    "COST": BASE+("dK", "dKN", "dS", "dF", "SS", "SP", "SM"),
    "BOTH": BASE+("dK", "dKN", "dS", "dF", "SS", "SF", "FS", "PF", "MF", "FP", "FM"),
    "ENERGY": BASE+("dK", "dKN", "dS", "dF", "eK", "eS", "eP", "eM"),
}
LOSSES = BASE + DIRECT + ("dF",) + CELL + ENERGY + ("oracle",)
BOOT_SHA = "daca8ecd2703010aabe8ba31d6fd9432143af6553898f50c1db32dbd5ad84374"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vec(x, n=12):
    v = np.asarray(x)
    require(v.shape == (n,) and v.dtype.kind in "iuf" and np.isfinite(v).all(), "invalid paired vector")
    return v.astype(float)


def data(obj, names):
    require(isinstance(obj, dict) and set(obj) == set(names), "bad arm list: expected "+str(names))
    out = {k: vec(obj[k]) for k in names}
    require(all(np.min(v) >= -1e-12 for v in out.values()), "negative loss")
    return out


def check(x, eps):
    x = vec(x)
    mu, drop = x.mean(), (x.sum()-x.max())/11
    return {"mean":float(mu), "drop_best":float(drop), "wins":int(np.sum(x>eps)),
            "pass":bool(mu>eps and drop>eps)}


def pair_test(x, a, refs, eps):
    terms = {k:check(x[k]-x[a],eps) for k in refs}
    return {"pass":all(r["pass"] for r in terms.values()), "details":terms}


def decide_model(inp):
    require(inp["j"]==list(range(12)), "require parent order 0..11")
    require(inp["audit_ok"] is True, "resolve data, implementation and view checks before gating")
    l = data(inp["L"], LOSSES)
    kl = data(inp["KLpos"], PRE+("dF",))
    def tol(k):
        x = inp["err"][k]
        require(type(x) in (float,int) and np.isfinite(x) and x>=0., "invalid discrepancy")
        return max(1e-9,10.*x)
    el, ep = tol("L"), tol("KLpos")
    for arm in ("raw","half","full","layer")+CELL+ENERGY:
        require(np.all(l["oracle"] <= l[arm]+el), "invalid scalar oracle bound: "+arm)
    out = {}
    for rn in ROUTES:
        out[rn] = {"local":pair_test(l,CAND[rn],REQUIRED[rn],el)}
    ap = out["ADDR"]
    ap["position"] = pair_test(kl,"dF",PRE,ep)
    need = ap["position"]["pass"] and not ap["local"]["pass"]
    ok = ap["local"]["pass"]
    if need and "KLword" in inp:
        word = data(inp["KLword"],REQUIRED["ADDR"]+("dF",))
        ap["word"] = pair_test(word,"dF",REQUIRED["ADDR"],tol("KLword"))
        ok = ap["word"]["pass"]
    require(need or "KLword" not in inp,"KLword outside the prespecified fallback")
    ap["pass"] = ap["position"]["pass"] and ok
    ap["need_word"] = need and "KLword" not in inp
    room = check(l["layer"]-l["oracle"],el)
    for name,field in (("COST","ndS"),("BOTH","ndF")):
        r = out[name]
        r["nondegenerate"] = check(inp[field],el)
        r["pass"] = r["local"]["pass"] and r["nondegenerate"]["pass"] and room["pass"]
    both = out["BOTH"]
    both["interaction"] = check(l["FS"]+l["SF"]-l["SS"]-l["FF"],el)
    both["pass"] = both["pass"] and both["interaction"]["pass"]
    out["ENERGY"]["pass"] = out["ENERGY"]["local"]["pass"] and room["pass"]
    return {"routes":out, "room":room, "eps_L":el, "eps_KLpos":ep}


def select(flags):
    scores = {r:sum(int(flags[m][r]) for m in MODELS) for r in ROUTES}
    # Python max preserves the first of equal maxima.
    best = max(ROUTES,key=scores.get)
    return best if scores[best] else None


def screen(obj):
    require(obj["schema"]=="r14-cal-v1" and set(obj["models"])==set(MODELS), "schema or model list")
    table = {m:decide_model(obj["models"][m]) for m in MODELS}
    pending = [m for m in MODELS if table[m]["routes"]["ADDR"]["need_word"]]
    result = {"models":table, "need_word":pending}
    if pending:
        return dict(result,status="NEED_CAL_WORD_KL",selected=None)
    flags = {m:{r:table[m]["routes"][r]["pass"] for r in ROUTES} for m in MODELS}
    best = select(flags)
    if best is None:
        return dict(result,status="NO_ROUTE",selected=None)
    anchors = {}
    for m in MODELS:
        l = obj["models"][m]["L"]
        # Match donor-free controls that cannot observe the current fine magnitudes.
        choices = list(BASE+("dK","dKN","dS"))
        if best in ("COST","BOTH"):
            choices.append("SS")
        if best=="ENERGY":
            choices += ["eK","eS"]
        scores = {k:float(np.mean(l[k])) for k in choices}
        anchors[m] = next(k for k in choices if scores[k] <= min(scores.values()) + table[m]["eps_L"])
    return dict(result,status="RUN_DEV",selected=best,candidate=CAND[best],
                mandatory=list(REQUIRED[best]),anchor=anchors,
                passed_models=[m for m in MODELS if flags[m][best]])


def indices():
    idx = np.random.default_rng(6123012).integers(0,24,(50000,48),dtype=np.int64)
    idx[:,24:] += 24
    require(hashlib.sha256(idx.astype("<i8",copy=False).tobytes()).hexdigest()==BOOT_SHA, "index hash")
    return idx


def family(cols):
    """Same simultaneous band construction as stat13_core.family. No adaptive arm selection."""
    require(isinstance(cols,dict) and len(cols)>0, "empty DEV family")
    names = sorted(cols)
    x = np.column_stack([vec(cols[k],48) for k in names])
    mu = x.mean(axis=0)
    ids = indices()
    counts = np.bincount((ids+48*np.arange(len(ids))[:,None]).ravel(),
                         minlength=48*len(ids)).reshape(-1,48)
    err = (counts/48) @ (x-mu)
    sd = err.std(axis=0,ddof=1)
    active = sd>1e-12
    q = (float(np.quantile(np.max(np.abs(err[:,active])/sd[active],axis=1),.95))
         if np.any(active) else None)
    rows = {}
    for i,k in enumerate(names):
        v = x[:,i]
        band = [float(mu[i]-q*sd[i]),float(mu[i]+q*sd[i])] if active[i] else None
        ordinary = np.quantile(err[:,i]+mu[i],[.025,.975]).tolist() if active[i] else None
        rows[k] = {"mean":float(mu[i]),"DEV2":float(v[:24].mean()),"DEV1":float(v[24:].mean()),
                   "ordinary":ordinary,"simultaneous":band,"sd":float(sd[i]),
                   "drop_best":float((v.sum()-v.max())/47),
                   "wins":int((v>1e-10).sum()),"ties":int((np.abs(v)<=1e-10).sum()),
                   "losses":int((v< -1e-10).sum())}
    return {"q":q,"indices_sha":BOOT_SHA,"n":len(names),"rows":rows}


def test():
    def vals(n):return [float(n)]*12
    def model():
        l = {k:vals(2) for k in LOSSES}
        l["oracle"] = vals(.1)
        return dict(j=list(range(12)),L=l,KLpos={k:vals(2) for k in PRE+("dF",)},
                    ndS=vals(0),ndF=vals(0),audit_ok=True,err=dict(L=0,KLpos=0,KLword=0))
    def pair(b,q):return screen({"schema":"r14-cal-v1","models":{"B":b,"Q":q}})
    require(pair(model(),model())["status"]=="NO_ROUTE","null")
    a=model()
    a["KLpos"]["dF"]=vals(1)
    require(pair(a,model())["status"]=="NEED_CAL_WORD_KL","conditional forward")
    a["KLword"]={k:vals(2) for k in REQUIRED["ADDR"]+("dF",)}
    a["KLword"]["dF"]=vals(1)
    require(pair(a,model())["selected"]=="ADDR","word")
    del a["KLword"]
    a["L"]["dF"]=vals(1)
    a["L"]["oracle"]=vals(2)
    require(pair(a,model())["selected"]=="ADDR","flat scalar direction must not veto estimation")
    c=model()
    c["L"]["SF"]=vals(1)
    require(pair(c,model())["status"]=="NO_ROUTE","degenerate")
    c["ndS"]=vals(1)
    require(pair(c,model())["selected"]=="COST","cost")
    j=model()
    j["L"]["FF"]=vals(.5)
    j["ndF"]=vals(1)
    require(pair(j,model())["selected"]=="BOTH","joint")
    j["L"]["SS"]=vals(4)
    require(pair(j,model())["status"]=="NO_ROUTE","false interaction")
    e=model()
    e["L"]["eF"]=vals(1)
    require(pair(e,model())["selected"]=="ENERGY","energy")
    e["L"]["eF"]=vals(2)
    e["L"]["eF"][0]=.1
    require(pair(e,model())["status"]=="NO_ROUTE","one page")
    require(pair(a,c)["selected"]=="ADDR","tie")
    flags={m:{r:r=="ENERGY" or (r=="ADDR" and m=="B") for r in ROUTES} for m in MODELS}
    require(select(flags)=="ENERGY","shared candidate takes priority")
    f=family({"test":np.arange(48),"flat":[0.]*24+[1.]*24})
    require(f["rows"]["test"]["DEV2"]==11.5 and f["rows"]["flat"]["simultaneous"] is None,"bands")
    return {"status":"synthetic_tests_passed","boot_sha":BOOT_SHA,"note":"No experimental data used."}


def unique(pairs):
    out={}
    for k,v in pairs:
        require(k not in out,"duplicate key "+k)
        out[k]=v
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cal",type=Path)
    group.add_argument("--family",type=Path)
    args=parser.parse_args()
    if args.cal or args.family:
        source = args.cal or args.family
        obj = json.loads(source.read_text(encoding="utf-8"),object_pairs_hook=unique)
        result = (screen if args.cal else family)(obj)
    else:
        result=test()
    print(json.dumps(result,indent=2,allow_nan=False))
