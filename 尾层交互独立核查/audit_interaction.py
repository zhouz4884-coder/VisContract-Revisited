"""Pooled evidence is deliberately avoided. Only previously saved local results are read.
A = visual reads at decoder layers [20,24), B = [24,28); 10 means A allowed, B blocked.
The primary contrast is score(10)+score(01)-score(11)-score(00).
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 20261227
NBOOT = 10000
EXPLORATORY = {"Doc-A":("Md","S1","D1"),"Doc-B":("Me","S2","D2"),"Text":("Mt","S3","T1")}
COMMON = ("revision","gpu","torch","cuda","versions","dtype","cfg","weights","engine","code")
KEYS = ["page","sample"]
FIELDS = ["score","sha","eos","tokens"]


def file_hash(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def get_job(r,job,files):
    p=r/(job+'.csv'); m=r/(job+'.json')
    for t in (p,m):
        files[t.name]=file_hash(t)
    df=pd.read_csv(p,dtype={"policy":str,"page":str,"sample":str,"sha":str})
    assert not df.duplicated(KEYS+["policy"]).any()
    assert df.score.between(0,1).all()
    assert df.eos.isin([False,True]).all()
    assert df.sha.str.fullmatch(r'[0-9a-f]{64}').all()
    meta=json.loads(m.read_text(encoding="utf8"))
    assert df["sample"].nunique()==meta["queries"]
    assert df["page"].nunique()==meta["pages"]
    assert df.groupby("sample").page.nunique().eq(1).all()
    entries={str(z['id']):[int(z["N"]),int(z["B"]),z["sha"],int(z["bytes"])] for z in meta["files"]}
    assert len(entries)==len(meta["files"])==meta["pages"]
    assert len({e[2] for e in entries.values()})==meta["pages"]
    assert set(entries)==set(df["page"])
    assert all(entries[str(z.page)][0]==int(z.N) for z in df.itertuples())
    for policy,sub in df.groupby("policy"):
        assert len(sub)==meta["queries"]
        assert abs(100*sub.score.mean()-meta["statistics"][policy]["mean"])<0.000051
    return df,meta["env"],entries


def arm(job,policy):
    df=job[0]
    z=df.loc[df.policy==policy].set_index(KEYS)[FIELDS].sort_index()
    assert len(z)==df["sample"].nunique()
    return z


def check_pair(a,b):
    assert a[2]==b[2]
    for k in COMMON:
        assert k in a[1] and k in b[1] and a[1][k]==b[1][k],k
    return a[1].get('uuid')==b[1].get('uuid')


def bootstrap(values,index):
    grp=values.groupby(level='page').mean()
    # Preserve numerical ordering for TextVQA IDs and lexicographic ordering for DocVQA.
    if all(str(k).isdigit() for k in grp.index):
        grp=grp.reindex(sorted(grp.index,key=int))
    assert not values.isna().any()
    pt=float(100*grp.mean())
    lo,hi=100*np.quantile(grp.to_numpy()[index].mean(1),(.025,.975))
    return [round(float(x),5) for x in [pt,lo,hi]]


def diagnostics(arms,ref2):
    base=arms['11']
    assert set(arms)==set(['11','10','01','00'])
    assert all(base.index.equals(x.index) for x in [*arms.values(),ref2])
    df=pd.concat({k:x for k,x in arms.items()},axis=1)
    df.columns=[f"{k}_{name}" for k,name in df.columns]
    sizes=df.groupby(level='page').size()
    assert sizes.nunique()==1
    n=len(sizes)
    idx=np.random.default_rng(SEED).integers(0,n,(NBOOT,n))
    score={k:x.score for k,x in arms.items()}
    f,a,b,z=[score[k] for k in ('11','10','01','00')]
    df["loss_A"]=f-b
    df["loss_B"]=f-a
    df["loss_joint"]=f-z
    df["interaction"]=a+b-f-z
    assert np.allclose(df.loss_joint-df.loss_A-df.loss_B,df.interaction)
    df["eos_all"]=np.logical_and.reduce([x.eos.to_numpy() for x in arms.values()])
    df["strict_case"]=(f==1)&(a==1)&(b==1)&(z==0)
    df["three_identical"]=(arms["10"].sha==base.sha)&(arms["01"].sha==base.sha)
    df["identical_strict"]=df.strict_case&df.three_identical
    df["strict_interaction"]=((a==1).astype(int)+(b==1).astype(int)-(f==1).astype(int)-(z==1).astype(int))
    df["ref_repeat_sha_match"]=(base.sha==ref2.sha)
    df["ref_repeat_score_match"]=(base.score==ref2.score)
    df["score_sign"]=np.where(df.interaction>1e-8,1,np.where(df.interaction< -1.e-8,-1,0))
    df["11_10_01_00_full_credit_pattern"]=["".join(str(int(v==1)) for v in row) for row in zip(f,a,b,z)]
    df["oracle_single"]=np.maximum(a,b)
    metrics={key:bootstrap(df[key],idx) for key in ["loss_A","loss_B","loss_joint","interaction","strict_interaction",
            "11_score","10_score","01_score","00_score","strict_case","oracle_single"]}
    diffs={k:bootstrap(x,idx) for k,x in {"A_when_B_missing":a-z,"A_with_B":f-b,
        "B_when_A_missing":b-z,"B_with_A":f-a,"A_minus_B":a-b}.items()}
    metrics.update(diffs)
    keys=["strict_case","eos_all","identical_strict","three_identical","ref_repeat_sha_match","ref_repeat_score_match"]
    event={k:int(df[k].sum()) for k in keys}
    event["untruncated_strict"]=int((df.strict_case&df.eos_all).sum())
    event["strict_pages"]=int(df[df.strict_case].index.get_level_values("page").nunique())
    event["identical_strict_pages"]=int(df[df.identical_strict].index.get_level_values("page").nunique())
    event["positive"]=int((df.score_sign>0).sum())
    event["negative"]=int((df.score_sign<0).sum())
    event["zero"]=int((df.score_sign==0).sum())
    table=dict(pages=n,questions=len(df),counts=event,estimates=metrics,
        strict_patterns=df["11_10_01_00_full_credit_pattern"].value_counts().sort_index().to_dict(),
        mean_single_selector_gap_pp=round(100*float(df.oracle_single.mean()-max(a.mean(),b.mean())),5),
        eos_all_only_pp=round(float(100*df.loc[df.eos_all,"interaction"].mean()),5),
        all_ref_hash_equal_only_pp=round(float(100*df.loc[df.ref_repeat_sha_match,"interaction"].mean()),5))
    return table,df


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path,default=HERE.parent/'结果')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--single-batch',nargs=3,metavar=("DOC_A","DOC_B","TEXT"))
    p.add_argument('--text-repeat',help='Optional extra Text run used only for repeatability')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    summaries={}; raw=[]; files={}; pages=set()
    label='paired' if not args.single_batch else 'onebatch'
    for index,(dataset,(mjob,sjob,djob)) in enumerate(EXPLORATORY.items()):
        m=get_job(args.inputs,mjob,files)
        s=get_job(args.inputs,sjob,files)
        d=get_job(args.inputs,djob,files)
        device_matches=check_pair(m,s)
        check_pair(d,s)
        assert arm(m,"ref").equals(arm(m,"repeat"))
        assert arm(d,"full").equals(arm(d,"duplicate"))
        hashes={v[2] for v in m[2].values()}
        overlap=len(pages&hashes);pages.update(hashes)
        old_arms={"11":arm(m,"ref"),"10":arm(m,"skip6"),"01":arm(m,"skip5"),"00":arm(s,"stop20")}
        if not args.single_batch:
            results,records=diagnostics(old_arms,arm(s,"ref"))
            results.update({"sources":[mjob,sjob,djob],"same_device_M_S":device_matches})
        else:
            fresh=get_job(args.inputs,args.single_batch[index],files)
            assert m[2]==fresh[2]
            check_pair(m,fresh)
            assert arm(fresh,"11").equals(arm(fresh,"copy"))
            results,records=diagnostics({k:arm(fresh,k) for k in old_arms},arm(fresh,"copy"))
            results['sources']=[args.single_batch[index]]
            results['script_sha256']=fresh[1].get('script','')
            if dataset=='Text' and args.text_repeat:
                rep=get_job(args.inputs,args.text_repeat,files)
                check_pair(fresh,rep)
                def canonical(x):
                    return x[0].sort_values(KEYS+['policy']).reset_index(drop=True)
                assert canonical(rep).equals(canonical(fresh))
                results['all_fields_same_on_text_repeat']={'job':args.text_repeat,'rows':len(fresh[0])}
            for k in old_arms:
                now=arm(fresh,k);before=old_arms[k]
                assert now.index.equals(before.index)
                records['historical_'+k+'_sha_match']=now.sha==before.sha
                results['mismatch_'+k]={'sha':int((now.sha!=before.sha).sum()),'score':int((abs(now.score-before.score)>1e-9).sum())}
            for phase in ("p","d"):
                ac={"11":arm(fresh,'11'),**{k:arm(fresh,phase+k) for k in ('10','01','00')}}
                outcome,tmp=diagnostics(ac,arm(fresh,'copy'))
                results['phase_'+phase]=outcome
                records[phase+'_interaction']=tmp.interaction
                for t in ('10','01','00'):
                    for attr in FIELDS:
                        records[f"{phase}{t}_{attr}"]=ac[t][attr]
            # Here 10 is question phase on, decode phase off, and 01 is the reverse.
            phase_both={'11':arm(fresh,'11'),'10':arm(fresh,'d00'),
                        '01':arm(fresh,'p00'),'00':arm(fresh,'00')}
            outcome,tmp=diagnostics(phase_both,arm(fresh,'copy'))
            results['question_as_A_decode_as_B']=outcome
            records['cross_phase_interaction']=tmp.interaction
            results['matched_four_layer_scores']={}
            idx=np.random.default_rng(SEED).integers(0,len(m[2]),(NBOOT,len(m[2])))
            for other in ('10','01','even','odd','abba','baab'):
                cand=arm(fresh,other)
                results['matched_four_layer_scores'][other]={'score':bootstrap(cand.score,idx),
                    'minus_full':bootstrap(cand.score-phase_both['11'].score,idx)}
                if other not in ('10','01'):
                    records[other+'_score']=cand.score
                    records[other+'_sha']=cand.sha
            results['phase_difference']=bootstrap(records.p_interaction-records.d_interaction,idx)
        results["file_hash_overlap_with_earlier_groups"]=overlap
        results["N_range"]=[min(z[0] for z in m[2].values()),max(z[0] for z in m[2].values())]
        idx=np.random.default_rng(SEED).integers(0,len(m[2]),(NBOOT,len(m[2])))
        aux={"dynamic_vs_static_same_late_count":(arm(d,"r_14"),arm(d,"weak_14")),
             "pivot_read_all_vs_static":(arm(s,"pre14"),arm(d,"cold_14")),
             "r14_vs_direct_across_batches":(arm(d,"r_14"),arm(s,"direct")),
             "end20_vs_stop23":(arm(s,"end20"),arm(s,"stop23")),
             "skip14_vs_ref":(arm(s,"skip14"),arm(s,"ref"))}
        results["prior_context"]={}
        for q,(left,right) in aux.items():
            assert left.index.equals(right.index)
            results["prior_context"][q]=dict(pp=bootstrap(left.score-right.score,idx),
                hash_mismatch=int((left.sha!=right.sha).sum()),score_mismatch=int((left.score!=right.score).sum()))
        records.insert(0,"dataset",dataset)
        summaries[dataset]=results
        raw.append(records.reset_index())
        print(dataset,results["estimates"]["interaction"],results["counts"])
    pd.concat(raw,ignore_index=True).to_csv(args.out/f"{label}_items.csv",index=False,float_format='%.14g')
    payload={"definition":"10+01-11-00. 10 keeps 20:24; 01 keeps 24:28. Mask on question and answer unless phase-specific.",
             "uncertainty":"Mean over pages. Within-page trial count equal in each dataset. Percentile 95% page bootstrap; no multiplicity or post-selection adjustment.",
             "seed":SEED,"resamples":NBOOT,"page_order":"numeric if all page identifiers are digit strings; lexical otherwise","numpy":np.__version__,"pandas":pd.__version__,
             "datasets":summaries,"source_sha256":files}
    (args.out/f"{label}_stats.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n",encoding='utf8')

if __name__=="__main__": main()

