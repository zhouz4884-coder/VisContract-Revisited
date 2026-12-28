"""NMBE page-resolved sensitivity checks. Requires an independent --write run of check_talk.
No stored answers are copied. Exact paired tests use rational ANLS differences.
"""
from __future__ import annotations
from bisect import bisect_left,bisect_right
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import argparse
import csv
import json
import math
import sys
sys.dont_write_bytecode=True
import numpy as np
import check_talk as a

TAGS="NMBE"
A,B="qcredit","qu33"


def signs(gaps):
    # The ANLS is a rational number with a short denominator. Do not let FP noise split ties.
    x=[Fraction(float(d)).limit_denominator(10**7) for d in gaps]
    assert all(abs(float(u)-v)<1.e-9 for u,v in zip(x,gaps))
    n=sum(v!=0 for v in x)
    pos=sum(v>0 for v in x)
    small=min(pos,n-pos)
    p=min(1.,2*sum(math.comb(n,i)for i in range(small+1))/(2**n))
    result=dict(positive=pos,negative=n-pos,zero=len(x)-n,sign_p=p,sign_p_x2=min(1.,2*p))
    if n>36:
        return result
    den=math.lcm(*(v.denominator for v in x))
    y=[int(v*den) for v in x if v]
    target=abs(sum(y))
    def sums(q):
        s=[0]
        for val in q:
            s=[x-val for x in s]+[x+val for x in s]
        return s
    # Exact two-tailed count of sign patterns with |sum| >= |observed sum|.
    left=sums(y[:n//2])
    right=sorted(sums(y[n//2:]))
    count=(sum(bisect_right(right,-target-u)+len(right)-bisect_left(right,target-u)
               for u in left) if target else 2**n)
    p=count/(2**n)
    result.update(shift_patterns=2**n, shift_as_extreme=count, permutation_p=p, permutation_p_x2=min(1.,2*p))
    return result


@lru_cache(None)
def draws(n):
    return np.random.default_rng(6122811).integers(n,size=(50000,n))


def outcome(x):
    v=np.array(x,float)
    ci=np.quantile(v[draws(len(v))].mean(1),[.025,.975,.0125,.9875,.025/8,1-.025/8])
    return dict(pages=len(v),mean=float(v.mean()),ci95=ci[:2].tolist(),ci2=ci[2:4].tolist(),
                ci8=ci[4:6].tolist(),**signs(v))


def raw_totals():
    assert a.sha(a.P/"confirm_lock.json")==a.HEADER_LOCK
    audit={}
    hashes=set()
    for tag in TAGS:
        d=a.read(a.P/f"Digest{tag}.json")
        b=a.result("Bank"+tag)
        t=a.result("Talk"+tag)
        assert d["tag"]==tag and d["script"]==a.sha(a.P/"readback.py")
        assert len(d["rows"])==len(t["items"])==len(b["items"])==96
        byte_sum=0
        s=set()
        for rec,p,r in zip(d["rows"],b["items"],t["items"]):
            assert rec==r["storage"] and len(rec)==15
            for arm,y in rec.items():
                assert y=={k:p["storage"][arm][k]for k in ("bytes","sha")}
                s.add(y["sha"])
                byte_sum+=y["bytes"]
            # All owners retain exactly the same complete visual support in all precision arms.
            N=p["N"]
            prices=b["env"]["prior"]["price"]
            assert all(len(p["config"][arm])==len(prices) and
                all(z[0]==N for z in p["config"][arm]) and
                sum((k+v)*w for (_,k,v),w in zip(p["config"][arm],prices))==6*sum(prices)
                for arm in a.QUANT)
            assert len({rec[arm]["bytes"]for arm in a.QUANT})==1
        assert not s&hashes
        hashes.update(s)
        layouts=b["items"][0]["config"]
        last=b["env"]["prior"]["sources"]["global"][-1]
        assert all([row[1:]for row in rec["config"][arm]]==[row[1:]for row in layouts[arm]]
                   for rec in b["items"]for arm in a.QUANT)
        audit[tag]=dict(digest_file=a.sha(a.P/f"Digest{tag}.json"),files=1440,unique=len(s),bytes=byte_sum,
                        source_bits={name:[layouts[name][idx][1:] for idx in [last-1,last]]
                                     for name in (A,B,"qread","qjoint_rate","qprior","qwriter")})
    return audit


def run(paired=False):
    stem="audit_NMBE"+("_paired" if paired else "")
    report=a.read(a.HERE/(stem+".json"))
    with (a.HERE/(stem+"_pages.csv")).open(encoding="utf8") as f:
        records={(r["model"],int(r["index"]),r["arm"]):r for r in csv.DictReader(f)}
    assert len(records)==5760
    tags=[a.result("Talk"+k)["items"]for k in TAGS]
    def get(policy,field="U"):
        return np.array([[float(records[k,i,policy][field])for i in range(96)]for k in TAGS])
    def gap(field="U",left=A,right=B):
        return get(left,field)-get(right,field)
    u=gap()
    v=u.mean(0)
    assert np.allclose(v,gap("U_fixed").mean(0))
    assert all(np.array_equal(get(k),get(k,"U_fixed")) for k in (A,B))
    assert abs(v.mean()-report["summaries"][TAGS]["comparisons"][B]["U"]["delta"])<1.e-8
    own=get(A,"own_max")
    assert np.array_equal(own,get(B,"own_max"))
    length=get(A,"len_first")
    assert np.array_equal(length,get(B,"len_first"))
    cut=(get(A,"cut_first")+get(B,"cut_first")+get(A,"cut_own")+get(B,"cut_own"))>0
    same=np.array([[y["answers"][A]["first"]["y"]["text"]==y["answers"][B]["first"]["y"]["text"]
                    for y in batch] for batch in tags])
    assert np.all(get(A,"len_own")[same]==get(B,"len_own")[same])
    firstdelta=gap("first")
    second=gap("fixed")
    # Symmetric decomposition of the MIN aggregator with the same frozen transcript on question two.
    p,q=get(A,"first"),get(B,"first")
    ax,bx=get(A,"fixed"),get(B,"fixed")
    contribution=(np.minimum(p,bx)-np.minimum(q,bx)+np.minimum(p,ax)-np.minimum(q,ax))/2
    residual=u-contribution
    assert np.allclose(residual,(np.minimum(q,ax)-np.minimum(q,bx)+np.minimum(p,ax)-np.minimum(p,bx))/2)
    eligible=(np.abs(v)>1.e-8)
    primary=outcome(v)
    fixed=outcome(gap("U_fixed").mean(0))
    assert primary==fixed
    scenario={"primary":primary,"same_fixed_history":fixed,
              "reset":outcome(gap("U_reset").mean(0)), "first":outcome(firstdelta.mean(0)),
              "second_own":outcome(gap("own").mean(0)),"second_fixed":outcome(second.mean(0)),
              "both_pp":outcome(100*gap("both").mean(0)),
              "best_for_qu33_if_censored":outcome((get(A,"censor_lo")-get(B,"censor_hi")).mean(0)),
              "best_for_credit_if_censored":outcome((get(A,"censor_hi")-get(B,"censor_lo")).mean(0))}
    for name in ("qjoint_rate","qread","qprior","qwriter","qu42","qu24"):
        scenario[name+"_vs_qu33"]=outcome(gap("U",name,B).mean(0))
        scenario["qcredit_vs_"+name]=outcome(gap("U",A,name).mean(0))
    if paired:
        scenario["pair_U"]=outcome(gap("pair_U").mean(0))
    for j,k in enumerate(TAGS):
        scenario[k]=outcome(u[j])
        scenario["omit_"+k]=outcome(np.delete(u,j,axis=0).mean(0))
    for k,ix in [("3n",[0,1]),("4",[2,3])]:
        scenario["lineage_"+k]=outcome(u[ix].mean(0))
    g4=np.array([False,False,True,True])[:,None]
    guard1=((length%32)==1)&g4
    guard2=((own%32)==1)&g4
    badshape=np.zeros_like(u,dtype=bool)
    for j,k in enumerate(TAGS):
        for event in report["records"][k]["disagreements"]:
            badshape[j,event["index"]]=True
    exclude={"no_truncation":cut.any(0),"no_33_first_any":(length==33).any(0),
             "no_G4_first_guard":guard1.any(0),"no_G4_own_guard":guard2.any(0),
             "no_G4_either_guard":(guard1|guard2).any(0),
             "no_known_equal_input_disagreement":badshape.any(0)}
    for name,remove in exclude.items():
        scenario[name]=outcome(v[~remove])
        scenario[name]["excluded"]=np.flatnonzero(remove).tolist()
    allsame=same.all(0)
    for lab,mask in [("same_first_text_all",allsame),("same_own_length_all",(get(A,"len_own")==get(B,"len_own")).all(0))]:
        scenario[lab]=outcome(v[mask])
    # Influence checks, never substituted for the registered full-panel statistic.
    loo=[]
    floor=[]
    for i in np.flatnonzero(eligible):
        x=np.delete(v,i)
        s=outcome(x)
        loo.append(dict(index=int(i),base=float(v[i]),**s))
        if v[i]>0:
            zero=v.copy()
            zero[i]=0.
            floor.append(dict(index=int(i),base=float(v[i]),**outcome(zero)))
    details=[]
    for i in np.flatnonzero(eligible|cut.any(0)):
        for j,k in enumerate(TAGS):
            if abs(u[j,i])<=1e-8 and not cut[j,i]:
                continue
            c=records[k,i,A]
            b=records[k,i,B]
            assert tags[j][i]["src"]==b["image"]==c["image"]
            case=dict(index=int(i),model=k,page_delta=float(v[i]),model_delta=float(u[j,i]),
                      contribution=float(u[j,i]/384),same_first_text=int(same[j,i]),
                      same_own_length=int(c["len_own"]==b["len_own"]),first_length=int(length[j,i]),
                      own_credit=int(c["len_own"]),own_u33=int(b["len_own"]),
                      own_batch_max=int(own[j,i]),fixed_batch_max=int(c["fixed_max"]),
                      first_guard=int(guard1[j,i]),own_guard=int(guard2[j,i]),
                      other_same_input_mismatch=int(badshape[j,i]),cap=int(cut[j,i]),
                      first_part=float(contribution[j,i]),second_part=float(residual[j,i]))
            for field in ("first","own","fixed","reset","U","U_reset"):
                case[field+"_c"]=float(c[field])
                case[field+"_u"]=float(b[field])
            if paired:
                case["matched_delta"]=float(c["pair_U"])-float(b["pair_U"])
            details.append(case)
    breakdown=dict(same_input_count=int(same.sum()),same_input_nonzero=int(((np.abs(u)>1.e-8)&same).sum()),
                   different_input_nonzero=int(((np.abs(u)>1.e-8)&~same).sum()),
                   same_contribution=float((u*same).mean()),different_contribution=float((u*~same).mean()),
                   first_part=float(contribution.mean()),second_part=float(residual.mean()),
                   contributions_by_model={k:float(u[i].mean()/4)for i,k in enumerate(TAGS)},
                   nonzero_cells_per_page=dict(Counter(map(int,(np.abs(u)>1.e-8).sum(0)))),
                   nonzero_pages=np.flatnonzero(eligible).tolist())
    # The cap bound lets truncated first turns change their own histories and any answer.
    # Invariant input hashes do not constrain hardware-induced drift on other pages.
    result=dict(support=raw_totals(),script=a.sha(Path(__file__)),source_audit=a.sha(a.HERE/(stem+".json")),
                scenarios=scenario,breakdown=breakdown,leave_one_active=loo,tie_one_win=floor)
    stem="sensitivity_NMBE"+("_paired"if paired else "")
    a.export(a.HERE/(stem+".json"),result)
    a.export(a.HERE/(stem+"_active.csv"),details)
    print("primary",primary)
    print("support",sum(v["files"]for v in result["support"].values()),
          sum(v["unique"]for v in result["support"].values()),sum(v["bytes"]for v in result["support"].values()))
    print("breakdown",breakdown)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--paired",action="store_true")
    args=parser.parse_args()
    run(args.paired)

