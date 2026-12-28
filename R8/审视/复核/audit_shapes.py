"""CPU-only secondary checks for shape-matched second answers. No answer text exported."""
import sys
sys.dont_write_bytecode=True
import numpy as np
from collections import Counter
import check_talk as a
from sensitivity import outcome, TAGS


def first_delta(x,y):
    # Zero-based first difference. The stop ID was stripped in the original records.
    left,right=x["ids"],y["ids"]
    for i,(u,v) in enumerate(zip(left,right)):
        if u!=v:
            return i
    return min(len(left),len(right)) if left!=right else -1


def run():
    panel=a.manifest()
    summary=a.read(a.HERE/"audit_NMBE_paired.json")
    assert summary["tags"]==TAGS and summary["paired"]
    counts={k:Counter() for k in a.CORE}
    vectors={k:{name:np.zeros((4,96)) for name in ("old","new","observed_solo","own","fixed","new_fixed","pessimistic")}
             for k in a.CORE}
    details=[]
    for j,tag in enumerate(TAGS):
        t=a.result("Talk"+tag)
        pair=a.result("Pair"+tag)
        assert pair["env"]["qa"]==t["attestation"]["env"]
        assert pair["env"]["script"]==a.sha(a.P/"audit_pair.py")
        for i,(x,y) in enumerate(zip(t["items"],pair["items"],strict=True)):
            assert x["index"]==y["index"]==i
            assert x["src"]==y["src"]==panel[i]["sha"] and x["qids"]==y["qids"]
            first,second=x["qids"]
            original=x["answers"]
            oldmax=max(p["own"]["length"] for p in original.values())
            pairmax=max(original[k]["own"]["length"] for k in a.CORE)
            assert pairmax>=original["full"]["fixed"]["length"]
            for key in a.CORE:
                u=original[key]
                p=y["answers"][key]
                old=u["own"]["y"]
                new=p["own"]
                previous_fixed=u["fixed"]["y"]
                same=p["same_history"]
                assert same==(u["first"]["y"]["text"]==original["full"]["first"]["y"]["text"])
                assert not same or new==p["fixed"]
                prior_disagree=same and old!=previous_fixed
                prior_solo=key in x["solo"] and x["solo"][key][1]!=old
                triggered=prior_disagree or prior_solo or new!=old
                assert triggered==("matched_solo" in p)
                ctrl=p.get("matched_solo",old)
                first_score=a.score(first,u["first"]["y"]["text"])
                score=lambda z:a.score(second,z["text"])
                old_u,new_u,solo_u,matched_fixed=[min(first_score,score(z))for z in (old,new,ctrl,p["fixed"])]
                c=counts[key]
                c.update(dict(n=1,same=same,different=not same,prior_unequal=prior_disagree,
                              prior_unequal_score=prior_disagree and score(old)!=score(previous_fixed),
                              paired_unequal=same and new!=p["fixed"],paired_score_effect=score(new)!=score(p["fixed"]),
                              paired_U_effect=new_u!=matched_fixed,
                              changed_output=old!=new, changed_score=score(old)!=score(new),
                              changed_U=old_u!=new_u,changed_fixed=previous_fixed!=p["fixed"],
                              triggered=triggered,truncated=not new["eos"]))
                pessimistic=0. if not u["first"]["y"]["eos"] or not new["eos"] else new_u
                if key=="qu33":
                    pessimistic=100. if not u["first"]["y"]["eos"] else first_score if not new["eos"] else new_u
                for col,value in [("old",old_u),("new",new_u),("observed_solo",solo_u),
                                  ("own",score(new)),("fixed",score(p["fixed"])),
                                  ("new_fixed",matched_fixed),("pessimistic",pessimistic)]:
                    vectors[key][col][j,i]=value
                if triggered:
                    details.append(dict(tag=tag,index=i,arm=key,history_equal=int(same),old_own_max=oldmax,
                        paired_max=pairmax,old_fixed_max=u["fixed"]["length"],length=u["own"]["length"],
                        old_U=old_u,new_U=new_u,solo_U=solo_u,score_first=first_score,
                        old_own=score(old),old_fixed=score(previous_fixed),own=score(new),fixed=score(p["fixed"]),
                        solo=score(ctrl),old_vs_new_first_difference=first_delta(old,new),
                        solo_vs_new_first_difference=first_delta(ctrl,new),solo_first_kl=p["first_kl"],
                        solo_max_abs=p["maxdiff"],matches_original=int(ctrl==old),matches_paired=int(ctrl==new)))
    result=dict(counts=counts,profiles={},cases=details)
    for key in ["qu33","cal"]:
        A,B=vectors["qcredit"],vectors[key]
        original=(A["old"]-B["old"]).mean(0)
        new=(A["new"]-B["new"]).mean(0)
        assert abs(new.mean()-summary["summaries"][TAGS]["comparisons"][key]["pair_U"]["delta"])<1e-8
        if key=="qu33":
            assert np.array_equal(A["new"],A["new_fixed"]) and np.array_equal(B["new"],B["new_fixed"])
        profiles={"original":original,"pair":new,"pair_minus_original":new-original,
                  "min_by_page":np.minimum(original,new),"max_by_page":np.maximum(original,new),
                  "selective_solo":(A["observed_solo"]-B["observed_solo"]).mean(0),
                  "fixed_history":(A["new_fixed"]-B["new_fixed"]).mean(0),
                  "truncation_pessimistic":(A["pessimistic"]-B["pessimistic"]).mean(0)}
        stats={k:outcome(v) for k,v in profiles.items()}
        stats["changed_pages"]=np.flatnonzero(abs(new-original)>1.e-8).tolist()
        stats["changed_nonzero_to_tie"]=np.flatnonzero((abs(new)<1.e-8)&(abs(original)>1.e-8)).tolist()
        result["profiles"][key]=stats
    a.export(a.HERE/"paired_shape_audit.json",result)
    a.export(a.HERE/"paired_shape_controls.csv",details)
    print("same histories",sum(r["same"]for r in counts.values()),"paired conflicts",
          sum(r["paired_unequal"]for r in counts.values()),"targeted replays",len(details))
    print("changed U",sum(r["changed_U"]for r in counts.values()))
    print("paired difference",result["profiles"]["qu33"]["pair"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run()
