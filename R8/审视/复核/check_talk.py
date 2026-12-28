"""Independent local audit of paired DocVQA records. No inference or answer export.
Run from any working directory. Never imports score_talk, inference code, or score_pair.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
from itertools import product
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
R = P / "results"
D = P / "Doc_dialog"
sys.path.insert(0, str(D))
import score_dialog as doc

SEED = 6122811
HEADER_LOCK = "859663f84712db00ae41d30791dc20402d14e6735180d65cf527810518afe39f"
TAGS = {"N":(30,20,5,2,256), "M":(35,20,5,2,256),
        "B":(35,15,5,1,512), "E":(42,24,6,2,512)}
BASE = ("full","flat","last","back","cal","read")
QUANT = ("qu33","qu42","qu24","qcredit","qread","qwriter","qjoint_rate","qprior","qraw")
POLICIES = BASE+QUANT
CORE = ("full","cal","qcredit","qu33")
FIELDS = ("first","own","fixed","reset")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def packed(obj):
    b=(json.dumps(obj,ensure_ascii=False,indent=1)+"\n").encode()
    return hashlib.sha256(b).hexdigest()


def result(name,path=R):
    data=read(path/(name+".json"))
    sig=data["attestation"]
    assert packed(data["env"])==sig["env"], name
    assert [packed(v) for v in data["items"]]==sig["items"], name
    return data


def manifest():
    lock=read(P/"confirm_lock.json")
    assert sha(P/"confirm_lock.json")==HEADER_LOCK
    assert all(sha(P/name)==h for name,h in lock.items())
    panel=doc.panel()
    active=doc.META["main"]["dialog96"]
    assert len(panel)==len(active)==len({x["parent"] for x in active})==96
    assert len({x["sha"] for x in panel})==96 and len(set(doc.ids()))==192
    assert {x["parent"] for x in active}.isdisjoint(x["parent"]for x in doc.META["main"]["cal12"])
    for page,x in zip(panel,active):
        assert page["sha"]==x["sha"] and [k["id"] for k in page["qs"]][:2]==x["qid"][:2]
        a,b=x["qid"][:2]
        assert all(doc.score_id(a,r)==0 for r in doc._answer(b))
        assert all(doc.score_id(b,r)==0 for r in doc._answer(a))
    return panel


def architecture(tag,rule):
    layers,src,period,h,global_d=TAGS[tag]
    globals_=[i for i in range(src) if (i+1)%period==0]
    owners=[i if i<src else src-1 if (i+1)%period==0 else src-2 for i in range(layers)]
    dimensions=[global_d if i in globals_ else 256 for i in range(src)]
    widths=[4*h*d for d in dimensions]
    assert rule["owner"]==owners and rule["price"]==widths and rule["n"]==layers
    assert rule["heads"]==h and rule["shared"]==layers-src and rule["window"]==512
    assert rule["sources"]["global"]==globals_
    return layers,src,h,dimensions,widths,owners,globals_


def optimize_bits(a,widths):
    """Exact independent DP over all 25 K/V pairs, no pruning by equal unit price."""
    unit=min(widths)
    costs=[u//unit for u in widths]
    target=6*sum(costs)
    opts=list(product(range(2,7),repeat=2))
    dp={0:(0.,())}
    for i,price in enumerate(costs):
        nxt={}
        for j,opt in enumerate(opts):
            for old,(score,chosen) in dp.items():
                b=old+price*sum(opt)
                if b<=target:
                    cand=score+float(a[i,j]),chosen+(opt,)
                    if b not in nxt or cand<nxt[b]:
                        nxt[b]=cand
        dp=nxt
    return [list(x)for x in dp[target][1]]


def layouts(reference,fit,arch):
    _,src,_,_,w,owner,globals_=arch
    orig=reference["cal"]
    samples=fit["cal"]
    assert len(samples)==len(orig)==12
    assert [(x["src"],x["qid"])for x in samples]==[(x["src"],x["qid"])for x in orig]
    assert not {x["src"]for x in samples}.intersection(x["sha"]for x in doc.panel())
    v=np.asarray([x["metric"]for x in samples],dtype=np.float64)
    assert v.shape==(12,len(owner),26)and np.isfinite(v).all() and v.min()>=0
    roots=np.asarray(owner)
    g=np.stack([v[:,roots==i].sum(1).mean(0)for i in range(src)])
    s=v[:,:src].mean(0)
    rates=np.array([4.**(-i)+4.**(-j)for i,j in product(range(2,7),repeat=2)])
    weights=reference["policy"]["measures"]
    joint=np.asarray(weights["joint"])[:,None]
    cost=g[:,1:]/np.maximum(1.e-12,g[:,:1])
    writer=s[:,1:]/np.maximum(1.e-12,s[:,:1])
    fan=np.bincount(roots)*np.array([6 if i in globals_ else 1 for i in range(src)])
    objectives=dict(qcredit=cost*joint, qraw=g[:,1:], qread=cost*np.array(weights["read"])[:,None],
                    qwriter=writer*np.array(weights["writer"])[:,None], qprior=fan[:,None]*rates[None,:],
                    qjoint_rate=joint*rates[None,:])
    quant={k:optimize_bits(v,w)for k,v in objectives.items()}
    for a,b in [(3,3),(4,2),(2,4)]:
        quant[f"qu{a}{b}"]=[[a,b]for _ in range(src)]
    assert quant=={"q"+k:x for k,x in fit["layouts"].items()}
    return quant


def optimal_row_loss(values,widths,n,minimum,budget):
    """A different exact check: 1D constrained cost minimization, floating point error tolerance."""
    unit=min(widths)
    B=budget//unit
    dp=np.full(B+1,np.inf)
    dp[0]=0.
    for price,value in zip(widths,values):
        u=price//unit
        nxt=np.full_like(dp,np.inf)
        for k in range(minimum,n+1):
            j=k*u
            if j<=B:
                np.minimum(nxt[j:],dp[:-j]+float(value)/k,out=nxt[j:])
        dp=nxt
    return dp[-1]


def check_policy(n,config,arch,quant,measures):
    _,size,_,_,widths,_,g=arch
    thin=(n+15)//16
    flat=(n+4)//5
    limit=sum(widths)*flat
    expected={"full":[n]*size,"flat":[flat]*size}
    for name in ("last","back"):
        left=limit-sum(widths)*thin
        a=[thin]*size
        for j,i in enumerate(reversed(g)):
            assert left%widths[i]==0
            m=left//widths[i]
            inc=min(n-thin,m) if name=="back" or j==0 else math.ceil(m/(len(g)-j))
            a[i]+=inc
            left-=inc*widths[i]
        assert left==0
        expected[name]=a
    for name,key in [("cal","joint"),("read","read")]:
        values=measures[key]
        rows=[v[0]for v in config[name]]
        assert all(thin<=a<=n for a in rows)
        loss=sum(v/k for v,k in zip(values,rows))
        best=optimal_row_loss(values,widths,n,thin,limit)
        assert math.isclose(best,loss,rel_tol=1e-10,abs_tol=1e-12), (name,best,loss)
        expected[name]=rows
    assert all(config[k]==[[a,16,16]for a in x]for k,x in expected.items())
    for name,array in quant.items():
        assert config[name]==[[n,*x]for x in array]
    assert set(config)==set(POLICIES)


def bill(n,s,layout,arch,quant):
    L,src,h,dims,prices,_,_=arch
    header=4*(8+L+5*src)
    prefix=s*sum(prices)
    codes=means=gains=0
    assert len(layout)==src
    for (rows,bk,bv),d in zip(layout,dims):
        if quant:
            assert rows==n and min(bk,bv)>=2 and max(bk,bv)<=6
            means+=4*h*d
            gains+=4*h*n
        else:
            assert bk==bv==16 and 0<rows<=n
        assert rows*h*d*(bk+bv)%8==0
        codes+=rows*h*d*(bk+bv)//8
    if quant:
        assert codes*32==6*n*sum(prices)
    charge=codes+means+gains
    return dict(prefix=prefix,header=header,means=means,gains=gains,codes=codes,
                charge=charge,total=charge+header+prefix,raw=(n+s)*sum(prices))


@lru_cache(None)
def score(key,text):
    return 100*doc.score_id(key,text)


def valid(y):
    assert set(y)=={"ids","text","eos"} and isinstance(y["text"],str)
    assert len(y["ids"])<=24 and y["eos"]==(len(y["ids"])<24)

def audit_tag(tag,panel,with_pairs):
    bank,talk,dev=[result(x+tag)for x in ("Bank","Talk","Dev")]
    prev=result("Price"+("Fix"if tag=="B"else "")+tag,P.parent/"R6/results")
    w,t,u=bank["env"],talk["env"],dev["env"]
    assert w["dev"]==dev["attestation"]["env"] and t["origin"]==bank["attestation"]["env"]
    assert w["key"]==t["key"]==tag and "vision_tower" in t["removed"]
    assert w["script"]==t["script"]==sha(P/"archive.py")
    assert w["engine"]==t["engine"]==sha(P/"engine4.py")
    assert t["chat"]==sha(P/"dialog_io.py") and t["executor"]==sha(P/"batch8.py")
    assert t["questions"]==sha(D/"dialog96.json")
    assert w["predictions"]==sha(P.parent/"R6/predictions.json")
    assert all(sha((D if f.startswith("dialog96.") else P)/f)==h for f,h in w["inputs"].items())
    for key in ("prior","config","code","weight_files","marker","stop","version","torch","arch","layers"):
        assert w[key]==t[key]==u[key],(tag,key)
    assert u["train"]==sha(P/"train8.py") and u["solver"]==sha(P/"bits.py") and u["quant"]==sha(P/"quant.py")
    assert u["fit"]["origin"]==prev["attestation"]["env"] and u["prior"]==prev["env"]["prior"]
    arch=architecture(tag,w["prior"])
    quant=layouts(prev["env"],u["fit"],arch)
    paired=None
    if with_pairs:
        paired=result("Pair"+tag)
        a=paired["env"]
        assert a["script"]==sha(P/"audit_pair.py")
        assert a["qa"]==talk["attestation"]["env"] and a["bank"]==bank["attestation"]["env"]
        assert a["questions"]==t["questions"] and "vision_tower" in a["removed"]
        assert a["names"]==list(CORE) and len(paired["items"])==96
        for key in ("engine","config","prior","code","weight_files","version","torch"):
            assert a[key]==t[key]
    assert len(bank["items"])==len(talk["items"])==len(panel)==96
    configs={}
    bills=[]
    rows=[]
    collisions=[]
    max_input=0
    digital=set()
    for i,(page,x,y) in enumerate(zip(panel,bank["items"],talk["items"])):
        assert x["src"]==y["src"]==page["sha"] and x["index"]==y["index"]==i
        assert x["qids"]==y["qids"]==[q["id"] for q in page["qs"][:2]]
        q1,q2=x["qids"]
        n=x["N"]
        s,sep=(6,[262144,108]) if tag in "NM" else (5,[258882])
        assert (x["s"],x["sep"])==(s,sep)
        assert sorted(x["order"])==list(range(n))
        assert (x["checked"]==(i==0)) and y["repeat"]
        if n not in configs:
            check_policy(n,x["config"],arch,quant,prev["env"]["policy"]["measures"])
            configs[n]=x["config"]
        assert configs[n]==x["config"]
        assert set(x["storage"])==set(y["storage"])==set(POLICIES)
        obs=y["answers"]
        assert set(obs)==set(POLICIES)|{"repeat"} and obs["repeat"]==obs["qcredit"]
        assert set(y["solo"])==(set(CORE) if i%12==0 else set())
        assert (x["native"] is not None)==(i%12==0)
        qbytes,rate=[],[]
        aliases={}
        for key in POLICIES:
            size=bill(n,s,x["config"][key],arch,key in QUANT)
            rec=x["storage"][key]
            assert rec["bytes"]==size["total"] and rec["charge"]==size["charge"]
            assert y["storage"][key]=={"sha":rec["sha"],"bytes":rec["bytes"]}
            assert len(rec["sha"])==64
            digital.add(rec["sha"])
            owner=aliases.setdefault(rec["sha"],key)
            if owner != key:
                assert x["config"][owner]==x["config"][key] and obs[owner]==obs[key]
            for earlier in aliases.values():
                if x["config"][earlier]==x["config"][key]:
                    assert rec["sha"]==x["storage"][earlier]["sha"]
            bills.append(dict(model=tag,index=i,arm=key,alias=owner,N=n,s=s,**size))
            if key in QUANT:
                qbytes.append(size["total"])
            elif key!="full":
                rate.append(size["total"])
            else:
                assert size["total"]==size["raw"]+size["header"]
        assert len(set(qbytes))==len(set(rate))==1 and qbytes[0]<=rate[0]
        if paired:
            pa=paired["items"][i]
            assert (pa["index"],pa["src"],pa["qids"])==(i,x["src"],x["qids"])
            assert set(pa["answers"])==set(CORE)
        for phase in FIELDS:
            lengths=[v[phase]["length"] for v in obs.values()]
            assert min(lengths)>0
            if phase!="own":
                assert len(set(lengths))==1
            max_input=max(max_input,max(lengths)+s+n+24)
        max_own=max(v["own"]["length"] for v in obs.values())
        fixed=obs["full"]["fixed"]["length"]
        assert fixed==obs["full"]["own"]["length"]
        for key in POLICIES:
            a=obs[key]
            assert set(a)==set(FIELDS)
            for phase in FIELDS:
                valid(a[phase]["y"])
            p1=a["first"]["y"]
            own=a["own"]["y"]
            given=a["fixed"]["y"]
            common=p1["text"]==obs["full"]["first"]["y"]["text"]
            if common:
                assert a["own"]["length"]==fixed
            values={f:score(q1 if f=="first" else q2,a[f]["y"]["text"]) for f in FIELDS}
            u0=min(values["first"],values["own"])
            v=dict(model=tag,index=i,image=x["src"],arm=key,
                   U=u0,U_fixed=min(values["first"],values["fixed"]),
                   U_reset=min(values["first"],values["reset"]),
                   both=int(u0==100),same_history=int(common),
                   exact_output=int(own==given),equal_score=int(values["own"]==values["fixed"]),
                   shape_changed=int(max_own!=fixed),own_max=max_own,fixed_max=fixed,
                   effect=values["own"]-values["fixed"],context=values["fixed"]-values["reset"],
                   U_firstgap=values["first"]-u0,
                   **values)
            for phase in FIELDS:
                v["len_"+phase]=a[phase]["length"]
                v["cut_"+phase]=int(not a[phase]["y"]["eos"])
            if common and own!=given:
                collisions.append(dict(model=tag,index=i,arm=key,own_L=max_own,fixed_L=fixed,
                                       own=values["own"],fixed=values["fixed"],changed_U=v["U"]!=v["U_fixed"]))
            # One endpoint cap on turn 1 can alter both turns. A cap only on turn 2 leaves turn 1 fixed.
            v["censor_lo"]=0. if v["cut_first"] or v["cut_own"] else u0
            v["censor_hi"]=100. if v["cut_first"] else values["first"] if v["cut_own"] else u0
            observations=[u0]
            if common:
                observations.append(v["U_fixed"])
            if i%12==0 and key in CORE:
                z1,z2=y["solo"][key]
                valid(z1)
                valid(z2)
                v["solo_same_first"]=int(p1==z1)
                v["solo_same_own"]=int(own==z2)
                v["solo_first"]=score(q1,z1["text"])
                v["solo_own"]=score(q2,z2["text"])
                v["solo_U"]=min(v["solo_first"],v["solo_own"])
                observations.append(v["solo_U"])
                if key=="full":
                    a1,a2=x["native"]
                    valid(a1)
                    valid(a2)
                    v["native_same_first"]=int(a1==p1)
                    v["native_same_own"]=int(a2==own)
                    v["native_U"]=min(score(q1,a1["text"]),score(q2,a2["text"]))
            if paired and key in CORE:
                test=pa["answers"][key]
                assert test["same_history"]==common
                assert not common or test["own"]==test["fixed"]
                for f in ("own","fixed"):
                    valid(test[f])
                    v["pair_"+f]=score(q2,test[f]["text"])
                    v["pair_match_"+f]=int(test[f]==a[f]["y"])
                v["pair_U"]=min(values["first"],v["pair_own"])
                v["pair_effect"]=v["pair_own"]-v["pair_fixed"]
                observations.append(v["pair_U"])
                if "matched_solo" in test:
                    valid(test["matched_solo"])
                    assert math.isfinite(test["first_kl"]) and test["first_kl"]>=0
                    v["probe_solo"]=score(q2,test["matched_solo"]["text"])
                    v["probe_kl"]=test["first_kl"]
                    observations.append(min(values["first"],v["probe_solo"]))
            v["obs_lo"]=min(observations)
            v["obs_hi"]=max(observations)
            rows.append(v)
    assert max_input<512
    return rows,bills,dict(max_length=max_input,unique_file_hashes=len(digital),disagreements=collisions,
                           archives={name:sha(R/(name+tag+".json")) for name in
                                     (["Bank","Talk","Pair"]if paired else ["Bank","Talk"])})

@lru_cache(None)
def draws():
    return np.random.default_rng(SEED).integers(96,size=(50000,96))


def bounds(values):
    a=np.asarray(values,dtype=float)
    assert a.shape==(96,) and np.isfinite(a).all()
    q=np.quantile(a[draws()].mean(1),[.025,.975,.0125,.9875])
    return dict(delta=float(a.mean()),pointwise=q[:2].tolist(),two_primary=q[2:].tolist(),
                wins=int((a>1e-8).sum()),losses=int((a< -1e-8).sum()),
                leave_one=[float((a.sum()-a.max())/95),float((a.sum()-a.min())/95)])


def summarize(rows,bills,tags,paired):
    subset=[x for x in rows if x["model"]in tags]
    def arm(name):
        return [x for x in subset if x["arm"]==name]
    def get(name,k):
        q=arm(name)
        matrix=np.array([[u[k]for u in q if u["model"]==t]for t in tags])
        assert matrix.shape==(len(tags),96)
        return matrix.mean(0)
    expected=[x["sha"] for x in doc.panel()]
    assert all([x["image"]for x in arm(k)if x["model"]==t]==expected for k in POLICIES for t in tags)
    result=dict(models=tags,pages=96,questions=192,estimates={},comparisons={},checks={},cost={})
    for key in POLICIES:
        active=arm(key)
        names=["U","first","own","fixed","reset","U_fixed","U_reset","both","same_history",
               "shape_changed","equal_score","effect","context","cut_first","cut_own"]
        if paired and key in CORE:
            names+=["pair_own","pair_fixed","pair_U","pair_effect","pair_match_own","pair_match_fixed"]
        result["estimates"][key]={k:float(get(key,k).mean()) for k in names}
        c=[v for v in bills if v["model"]in tags and v["arm"]==key]
        result["cost"][key]=dict(n=len(c),low=min(x["total"]for x in c),high=max(x["total"]for x in c),
            sum=sum(x["total"]for x in c),raw=sum(x["raw"]for x in c),
            pct=100*sum(x["total"]for x in c)/sum(x["raw"]for x in c),
            alias=dict(Counter(v["alias"] for v in c if v["alias"]!=key)))
        same=[x for x in active if x["same_history"]]
        diff=[x for x in active if not x["same_history"]]
        check=dict(n_same=len(same),n_different=len(diff),
                   equal_input_unequal_output=sum(1-x["exact_output"] for x in same),
                   equal_input_unequal_score=sum(1-x["equal_score"] for x in same),
                   same_contribution=sum(x["effect"]for x in same)/len(active),
                   different_contribution=sum(x["effect"]for x in diff)/len(active),
                   own_minus_reset=bounds(get(key,"own")-get(key,"reset")),
                   own_minus_fixed=bounds(get(key,"effect")))
        if key in CORE:
            audited=[x for x in active if "solo_U" in x]
            assert len(audited)==8*len(tags)
            check.update(solo_n=len(audited),solo_first=sum(v["solo_same_first"]for v in audited),
                         solo_own=sum(v["solo_same_own"]for v in audited),
                         solo_U_same=sum(v["solo_U"]==v["U"] for v in audited))
            if key=="full":
                check.update(native_first=sum(v["native_same_first"]for v in audited),
                             native_own=sum(v["native_same_own"]for v in audited),
                             native_U_same=sum(v["native_U"]==v["U"] for v in audited))
            if paired:
                check.update(pair_n=len(active),pair_own_diff=sum(1-x["pair_match_own"]for x in active),
                         pair_fixed_diff=sum(1-x["pair_match_fixed"]for x in active),
                         pair_own_minus_fixed=bounds(get(key,"pair_effect")),
                         pair_U_change=bounds(get(key,"pair_U")-get(key,"U")),
                         probe_n=sum("probe_solo"in x for x in active),
                         max_probe_kl=max((x["probe_kl"] for x in active if "probe_kl" in x),default=None))
        result["checks"][key]=check
    for name in POLICIES:
        if name=="qcredit":
            continue
        A,B="qcredit",name
        c={m:bounds(get(A,m)-get(B,m))for m in ["U","first","own","fixed","reset","U_reset","U_fixed"]}
        c["both_pp"]=bounds(100*(get(A,"both")-get(B,"both")))
        for k in ["obs","censor"]:
            c[k+"_range"]=[float((get(A,k+"_lo")-get(B,k+"_hi")).mean()),
                           float((get(A,k+"_hi")-get(B,k+"_lo")).mean())]
        if paired and name in CORE:
            c["pair_U"]=bounds(get(A,"pair_U")-get(B,"pair_U"))
            c["pair_own"]=bounds(get(A,"pair_own")-get(B,"pair_own"))
        result["comparisons"][name]=c
    return result


def export(path,data):
    # Only write below the directory of this audit, never inside the source result collection.
    assert path.parent.resolve()==HERE
    if path.suffix==".csv":
        import io
        f=io.StringIO(newline="")
        fields=list(dict.fromkeys(k for row in data for k in row))
        out=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        out.writeheader()
        out.writerows(data)
        payload=f.getvalue().encode()
    else:
        payload=(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+"\n").encode()
    if path.exists():
        assert path.read_bytes()==payload, f"Refusing to overwrite a different audit {path}"
    else:
        with path.open("xb") as f:
            f.write(payload)


def run(tags,paired,write):
    assert len(tags)>0 and len(set(tags))==len(tags) and all(t in TAGS for t in tags)
    panel=manifest()
    answers,files=[],[]
    checks={}
    for tag in tags:
        a,b,j=audit_tag(tag,panel,paired)
        answers.extend(a)
        files.extend(b)
        checks[tag]=j
    summary={}
    for names in dict.fromkeys([*tags,tags]):
        out=summarize(answers,files,names,paired)
        summary[names]=out
        print(names,"qcredit",round(out["estimates"]["qcredit"]["U"],5))
        for k in ("cal","qu33","qjoint_rate"):
            d=out["comparisons"][k]
            print("  vs",k,round(d["U"]["delta"],5),np.round(d["U"]["two_primary"],5),
                  "bounds",np.round(d["obs_range"],5),"paired",round(d["pair_U"]["delta"],5)if "pair_U"in d else None)
    package=dict(tags=tags,paired=paired,records=checks,seed=SEED,lock=HEADER_LOCK,scope="primary" if set(tags)==set(TAGS) else "interim",
                 summaries=summary,grade_sha=sha(D/"score_dialog.py"))
    if write:
        name="audit_"+tags+("_paired" if paired else "")
        export(HERE/(name+".json"),package)
        export(HERE/(name+"_pages.csv"),answers)
        export(HERE/(name+"_bytes.csv"),files)
    return package


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli=argparse.ArgumentParser()
    cli.add_argument("--tags",default="EM",help="Use NMBE for the four frozen checkpoints")
    cli.add_argument("--paired",action="store_true",help="Also verify PairX same-shape histories")
    cli.add_argument("--write",action="store_true",help="Write new reports next to this file")
    args=cli.parse_args()
    run(args.tags,args.paired,args.write)
