"""V2 matched-shape delta injection. Baselines are untouched native kernel outputs.
No previous study file is modified. Run only after the locked N/X/W predictions exist.
"""
from pathlib import Path
import argparse,hashlib,json,time,sys
import torch
import a9path as base
import a9math as am
import a9locks as locks

def digest_tensor(x):
    return hashlib.sha256(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def frozen_kl(full,z):
    lp=full.double().log_softmax(-1)
    p=lp.exp()
    return (p*(lp-z.double().log_softmax(-1))).sum(-1)


def calc4(teacher,z):
    a=z.double()
    add=a[1]+a[2]-a[0]
    x,y,u,v,plus=frozen_kl(teacher,torch.cat([a,add[None]],0)).tolist()
    g0=y-x
    g1=v-u
    gamma=g1-g0
    G=plus-y-u+x
    R=v-plus
    err=abs(gamma-G-R)
    assert err<1.e-9
    return dict(loss=[x,y,u,v],add=plus,g0=g0,g1=g1,gamma=gamma,G_KL=G,R=R,
                identity_error=err,additive_g1=g0+G)


def response(q,k,v,mask,scale):
    # Both sides always use identical batched shapes, strides, dtype and reduction order.
    return am.visual(q.float().contiguous(),k.contiguous(),v.contiguous(),mask.contiguous(),scale)


def inject(z,alpha,txt,mu,other,alpha_new):
    # Difference of two conditional mixtures. Never re-round the unperturbed recipient.
    change=alpha_new*(other-mu)+(alpha_new-alpha)*(mu-txt)
    return (z.float()+change.transpose(1,2)).to(z.dtype),change


def setup_controls(plan):
    if hasattr(plan,"four_groups"):
        plan.equal.extend(zip([f"raw_{code}"for code in locks.CORNERS],
                              [f"natural_{code}"for code in locks.CORNERS]))
    elif "C"in plan.ix:
        plan.equal.append(("C","raw"))
    elif "cc"in plan.ix:
        plan.equal.append(("cc","raw"))
    return plan


class IncRunner(base.Runner):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.observer=None

    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.m.layers.get(id(mod))
        if i is None:
            return self.e.ORIG(mod,q,k,v,attention_mask,**kw)
        assert i==len(self.seen) and self.history+q.size(2)==k.size(2)
        self.seen.append(i)
        plan=self.plan
        s,end=plan.s,plan.end
        scale=kw["scaling"]
        a,b,pm=self.rows[i]
        K=torch.cat((a,k),2)
        V=torch.cat((b,v),2)
        n=q.size(2)
        M=q.new_zeros(self.size,1,n,K.size(2))
        M[:,:,:,:end]=pm[:,None,None,:]
        M[:,:,:,end:end+self.width]=self.padmask[:,None,None,:]
        if n>1:
            M[:,:,:,-n:]+=q.new_full((n,n),-torch.inf).triu_(1)
        kw.pop("is_causal",None)
        z,w=self.e.ORIG(mod,q,K,V,M,is_causal=False,**kw)
        if self.observer is not None and self.history==0:
            z=self.observer(i,q,z,k,v)
        if self.history and not self.rolling:
            return z,w
        if self.measure and i in plan.capture_layers:
            self.collect_queries[i]=q[:,:,-1:].float().clone()
        if i in self.early:
            ids,pk,pv,newmask=self.early[i]
            qa=q[ids]
            old_mask=M[ids,:,:,s:end]
            al,_,_=am.partition(qa,K[ids],V[ids],M[ids],s,end,scale)
            left=response(qa,K[ids,:,s:end],V[ids,:,s:end],old_mask,scale)
            right=response(qa,pk[:,:,s:end],pv[:,:,s:end],newmask[:,None,None,s:end].expand_as(old_mask),scale)
            change=al*(right-left)
            z=z.clone()
            z[ids]=(z[ids].float()+change.transpose(1,2)).to(z.dtype)
        if i!=plan.target and i not in getattr(plan,"extra_targets",()):
            return z,w
        q0=q[:,:,-1:,:].float()
        al,txt,usual=am.partition(q0,K,V,M[:,:,-1:,:],s,end,scale)
        old_al=al.clone()
        kk,vv,mm=K[:,:,s:end],V[:,:,s:end],M[:,:,-1:,s:end]
        mu=response(q0,kk,vv,mm,scale)
        if i==plan.target:
            ck,cv,cm=self.contents
            ks,vs,vm=ck[:,:,s:end],cv[:,:,s:end],cm[:,None,None,s:end]
            ask=q0.index_select(0,self.query_ids)
            if self.wrong:
                ask[self.wrong]=am.wrong_query(q0[self.wrong],ask[self.wrong])
            other=response(ask,ks,vs,vm,scale)
            new=plan.at_target(self,q0,al,txt,mu,other,ks,vs,vm,scale)
            alpha_new=al.index_select(0,self.alpha_ids)
            selected=self.targets
        else:
            # Late query locks use the live 00 reader at the SAME layer and position.
            selected=plan.four_groups["lateQ"]
            ask=q0.clone()
            ask[selected]=q0[plan.ix["natural_00"]].expand(len(selected),-1,-1,-1)
            new=response(ask,kk,vv,mm,scale)
            alpha_new=al
        baseline=z[:,-1:]
        result,change=inject(baseline,old_al,txt,mu,new,alpha_new)
        if self.measure and i==plan.target:
            old=am.combine(old_al,txt,usual).transpose(1,2)
            gap=old-baseline.float()
            actual=(result.float()-baseline.float()).transpose(1,2)
            self.trace.update(direct_max=float(gap.abs().max()),
                direct_rms=float(gap.square().mean().sqrt()),
                direct_bf16_max=float((old.to(z.dtype)-baseline).abs().max()),
                m_reduction_gap=float((usual-mu).abs().max()),
                delta_norm=am.finite_array(change.flatten(1).norm(dim=1)),
                cast_delta_norm=am.finite_array(actual.flatten(1).norm(dim=1)))
            if hasattr(plan,"four_groups"):
                always=plan.four_groups["natural"]+plan.four_groups["raw"]
            else:
                always=[idx for idx,r in enumerate(plan.rows) if r.query is None and r.alpha is None and r.content is None]
            always=sorted(set(always+[0]))
            assert torch.equal(new[always],mu[always]) and torch.equal(alpha_new[always],old_al[always])
            assert torch.equal(result[always],baseline[always])
            self.trace["noop_max"]=float(actual[always].abs().max())
            assert self.trace["noop_max"]==0 and torch.isfinite(result).all()
            if "removed" in self.trace:
                for label,spec in self.trace["removed"].items():
                    active=plan.four_groups[label]
                    # Refer to the actual rounded injected delta in this run.
                    spec["partition_cast_norm"]=spec["after_cast_norm"]
                    spec["after_cast_norm"]=actual[active].norm(dim=-1).flatten().tolist()
        z=z.clone()
        z[selected,-1:]=result[selected]
        if i==plan.target and "sham"in plan.ix:
            j=plan.ix["sham"]
            z[j,-1:]=z[j,-1:].float().clone().to(z.dtype)
        return z,w

    def phase(self,seqs,width,generate,*,same_history,measure=True):
        z,rec=super().phase(seqs,width,generate,same_history=same_history,measure=measure)
        if same_history:
            pre=rec["kl"]
            rec["kl"]=am.finite_array(frozen_kl(z[0],z))
            rec["fp32_kl_max_gap"]=max(abs(u-v)for u,v in zip(pre,rec["kl"]))
            if "tables" in rec:
                old=rec["tables"]
                rec["tables"]={a:calc4(z[0],z[j])for a,j in self.plan.four_groups.items()}
                rec["fp32_R_max_gap"]=max(abs(v["R"]-old[k]["R"])for k,v in rec["tables"].items())
                assert rec["tables"]["raw"]==rec["tables"]["natural"]
            rec["full_sha"]=digest_tensor(z[0])
            if hasattr(self.plan,"four_groups"):
                rec["raw_sha"]=[digest_tensor(z[j])for j in self.plan.four_groups["raw"]]
        return z,rec

def evaluate(plan,engine,free,rolling,repeat):
    runner=IncRunner(setup_controls(plan),engine,rolling)
    page=plan.p
    first,fixed=page.histories()
    def phase(inputs,width,same):
        z,rec=runner.phase(inputs,width,free,same_history=same)
        rec["repeat"]=repeat
        if repeat:
            zz,again=runner.phase(inputs,width,free,same_history=same,measure=False)
            assert torch.equal(z,zz) and rec["answers"]==again["answers"]
        return rec
    first_rec=phase([first]*runner.size,len(first),True)
    own=None
    if free:
        own=[page.seq(1,first_rec["answers"][plan.names[j]]["text"])for j in plan.parents]
    width=max(128,len(fixed),max(map(len,own))if own else 0)
    fixed_rec=phase([fixed]*runner.size,width,True)
    auto=phase(own,width,False)if free else None
    if free:
        for i,k in enumerate(plan.names):
            if k in plan.real and own[i]==fixed:
                assert auto["answers"][k]==fixed_rec["answers"][k],("fixed history",k)
    return dict(design=plan.describe(),first=first_rec,fixed=fixed_rec,own=auto)


def ready(core):
    f=Path("Forecast/forecast.lock.json")
    lock=core.read(f)
    assert core.digest(f)=="8f61c01cda0bb2c463218b493395a67b7ca08754dcbedc45fb10c67030fe8361"
    assert len(lock["hashes"])==38
    assert all(core.digest(f.parent/q)==h for q,h in lock["hashes"].items())
    return core.digest(f)


@torch.inference_mode()
def run(args):
    import core9 as core
    import engine4 as e
    assert not args.remove or args.part in ("N","X","W") and not args.free
    assert not args.every or args.free and args.part in ("A1","A2low","A3")
    assert args.part!="A0" or not args.free
    assert args.tag=="B"
    assert set(args.corners)<=set("0123")
    assert all(k in ("qu33","qcredit","cal","qjoint_rate")for k in args.bases.split(","))
    forecast=ready(core) if args.part in ("N","X","W","A3","A2low") else None
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    dest=Path(args.job)
    assert not dest.exists()
    m=e.Model(args.tag)
    source=Path("../R6/PriceFixB/env.json")
    ref=core.read(source)
    assert ref["prior"]==m.rule
    groups=base.variants(args)
    env=core.stamp(m,__file__)
    env.update(math=core.digest(am.__file__),locks=core.digest(locks.__file__),legacy=core.digest(base.__file__),
               forecast=forecast,origin=core.digest(source),part=args.part,split_name=args.split,
               variants=groups,autonomous=args.free,every_step=args.every,removal=args.remove,
               uuid=str(torch.cuda.get_device_properties(0).uuid),input_order=core.SPLIT[args.split],
               torch_tf32=False,dialog=core.digest(Path(e.__file__).parent/"dialog_io.py"),
               incremental=True,precision="native-BF16 plus float32 delta; float64 vocab KL")
    dest.mkdir()
    core.write(dest/"env.json",env)
    t0=core.cuda()
    for j,p in enumerate(core.pages(m,args.split)):
        item=dict(index=p.idx,src=p.src,qids=[q["id"]for q in p.qs],N=p.N,s=p.s,start=p.start,
                  teacher=am.signature(p.teacher()),fixed_histories=[am.signature(seq)for seq in p.histories()],
                  codebook=am.signature(p.meta["config"]),prefix_sha={k:v["sha"]for k,v in p.meta["storage"].items()},
                  results={})
        torch.cuda.reset_peak_memory_stats()
        for v in groups:
            t=core.cuda()
            plan=base.make_plan(args.part,p,v,core,ref["policy"]["measures"]["joint"])
            x=evaluate(plan,e,args.free,args.every,j==0)
            x["seconds"]=core.cuda()-t
            x["peak"]=int(torch.cuda.max_memory_allocated())
            item["results"][v]=x
            print(j,p.idx,v,len(plan.rows),round(x["seconds"],3),x["peak"]//2**20,flush=True)
            del plan
        core.write(dest/f"i{j:04d}.json",item)
    assert j+1==len(env["input_order"])
    print("completed",j+1,round(core.cuda()-t0,2),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("tag",choices=["B"])
    parser.add_argument("part",choices=["N","X","W","A1","A3","A2low","A0"])
    parser.add_argument("--split",choices=["smoke","dev","stress"],default="smoke")
    parser.add_argument("--free",action="store_true")
    parser.add_argument("--every",action="store_true")
    parser.add_argument("--remove",action="store_true")
    parser.add_argument("--bases",default="qu33,qcredit")
    parser.add_argument("--corners",default="0")
    run(parser.parse_args())

