"""Optional matched-history autonomous A0 and local-H controls. Only diagnostic branches.
The locked a9path.py stays unchanged. Every shadow trajectory follows its own recipient.
"""
from pathlib import Path
import argparse
import sys
import torch
import math
import a9path as base
import a9locks as locks
import a9math as am


class CrossFree(base.Cross):
    def __init__(self,page,weights):
        super().__init__(page,weights)
        for arm in list(self.rows):
            if arm.query=="full":
                arm.query=self.add("fq_"+arm.name,"full",follow=arm.name)
        while len(self.rows)%8:
            self.add("pad_"+str(len(self.rows)),"full",follow="full")
        self.finish()


class FreeH(locks.Lock):
    """One pair of fresh 00 and 10 donor trajectories for each active corner and operator."""
    def __init__(self,p,table):
        base.Plan.__init__(self,p)
        assert self.S==14 and self.target==24
        self.mode="free_H"
        self.versions=[self.table("cell"+k,x)for k,x in zip(locks.CORNERS,table)]
        self.changed=[i for i,(a,b) in enumerate(zip(table[0],table[1])) if a!=b]
        self.labels={}
        self.group("raw",raw=True)
        self.group("natural")
        self.group("early",layers=self.early)
        self.group("zero")
        self.moves=["remove","random","shuffle","alpha_norm"]
        self.guide_map={}
        for kind in self.moves:
            self.group(kind)
            for k in self.labels[kind]:
                self.guide_map[k]=[self.add("ref"+str(i)+"_"+k,self.versions[i],follow=k)for i in (0,1)]
        while len(self.rows)%8:
            self.add("pad_"+str(len(self.rows)),"full",follow="full")
        self.equal=[("zero_"+c,"natural_"+c)for c in locks.CORNERS]
        self.query_equal=[("early_00","early_01"),("early_10","early_11")]
        self.finish()
        self.four_groups={u:[self.ix[k]for k in labels]for u,labels in self.labels.items()}
        self.capture_layers={self.S,self.target}
        self.extra_targets=[]
        self.rngseed=int(locks.hashlib.sha256(("a9/H/v1/"+p.src).encode()).hexdigest()[:15],16)
        self.notes=dict(config=table,donors=self.guide_map,seed=self.rngseed,corners=locks.CORNERS,
                        costs=[sum((p//min(self.rule["price"]))*sum(u)for p,u in zip(self.rule["price"],c))
                               for c in table],mode=self.mode)
        assert self.notes["costs"][0]==self.notes["costs"][1] and self.notes["costs"][2]==self.notes["costs"][3]
        for k in range(len(table[0])):
            if k!=self.S:
                assert table[0][k]==table[2][k]and table[1][k]==table[3][k]
        assert table[0][self.S]==table[1][self.S] and table[2][self.S]==table[3][self.S]

    def at_target(self,runner,q,alpha,t,m,new,ks,vs,vm,scale):
        # Parent diagnostic computes common-history identities only, never on mixed histories.
        super().at_target(runner,q,alpha,t,m,new,ks,vs,vm,scale)
        slots=[self.ix[name]for name in self.guide_map]
        from0=[self.ix[ref[0]]for ref in self.guide_map.values()]
        from1=[self.ix[ref[1]]for ref in self.guide_map.values()]
        assert all(runner.plan.parents[i]==r and runner.plan.parents[j]==r
                   for r,i,j in zip(slots,from0,from1))
        baseid=self.four_groups["natural"]
        # The two S encodings are image-only. Never borrow any text state from another branch.
        def read(donors,col):
            idx=[baseid[col]]*len(donors)
            return am.visual(q[donors],ks[idx],vs[idx],vm[idx],scale)
        H=(read(from1,2)-read(from0,2))-(read(from1,0)-read(from0,0))
        wrong=locks.wrong_directions(H,self.rngseed)
        if runner.measure:
            assert all(torch.equal(q[i],q[baseid[0]])for i in from0)
            assert all(torch.equal(q[i],q[baseid[1]])for i in from1)
            assert float((H-H[:1]).abs().max())<.002
        randomized=wrong["random"]
        # Use a single null orientation per head across the four cells; scale per current history.
        common=am.norm_match(randomized[:1].expand_as(H),H)
        raw={"remove":H,"random":common,"shuffle":wrong["shuffle"]}
        out=new.clone()
        stats={}
        for j,key in enumerate(self.moves):
            idx=self.four_groups[key]
            assert slots[4*j:4*j+4]==idx
            sign=H.new_tensor([1.,-1.,-1.,1.])[:,None,None,None]
            block=slice(4*j,4*j+4)
            before=am.combine(alpha[idx],t[idx],new[idx])
            wanted=alpha[idx]*H[block].norm(dim=-1,keepdim=True)/4
            if key=="alpha_norm":
                axis=(new[idx]-t[idx]).norm(dim=-1,keepdim=True)
                amp=wanted/axis.clamp_min(1.e-24)
                pref=alpha[idx]-sign*amp
                other=alpha[idx]+sign*amp
                chosen=torch.where((pref>=0)&(pref<=1),pref,other)
                alpha[idx]=chosen.clamp(0.,1.)
                runner.trace["alpha_clipped"]=int(((chosen<0)|(chosen>1)).sum())
            else:
                out[idx]=new[idx]-sign*raw[key][block]/4
            after=am.combine(alpha[idx],t[idx],out[idx])
            stats[key]=dict(H=H[block].norm(dim=-1).flatten().tolist(),
                   requested= wanted.flatten().tolist(),actual=(after-before).norm(dim=-1).flatten().tolist(),
                   after_cast=(after.to(self.dtype).float()-before.to(self.dtype).float()).norm(dim=-1).flatten().tolist())
        runner.trace["autonomous_H"]=stats
        return out


@torch.inference_mode()
def main(args):
    import core9 as c
    import engine4 as e
    assert args.tag=="B"
    d=Path(args.job)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    assert not d.exists()
    m=e.Model(args.tag)
    d.mkdir()
    mode=args.mode
    source=Path("../R6/PriceFixB/env.json")
    r=c.read(source)
    assert r["prior"]==m.rule
    version="A0"if args.part=="A0"else mode
    free=mode in ("free_H","free") or args.part=="A0"
    env=c.stamp(m,base.__file__)
    env.update(math=c.digest(am.__file__),extension=c.digest(__file__),locks=c.digest(locks.__file__),
               origin=c.digest(source),part=args.part,split_name=args.split,variants=[version],autonomous=free,
               every_step=False,removal=mode in ("remove","free_H"),uuid=str(torch.cuda.get_device_properties(0).uuid),
               input_order=c.SPLIT[args.split],torch_tf32=False,dialog=c.digest(Path(e.__file__).parent/"dialog_io.py"))
    c.write(d/"env.json",env)
    start=c.cuda()
    for j,p in enumerate(c.pages(m,args.split)):
        torch.cuda.reset_peak_memory_stats()
        t0=c.cuda()
        if args.part=="A0":
            plan=CrossFree(p,r["policy"]["measures"]["joint"])
        elif mode=="free_H":
            plan=FreeH(p,c.TABLES[args.part])
        else:
            plan=locks.Lock(p,c.TABLES[args.part],mode)
        result=base.evaluate(plan,e,free,False,j==0)
        result.update(seconds=c.cuda()-t0,peak=int(torch.cuda.max_memory_allocated()))
        record=dict(index=p.idx,src=p.src,qids=[q["id"]for q in p.qs],N=p.N,s=p.s,start=p.start,
            teacher=am.signature(p.teacher()),fixed_histories=[am.signature(seq)for seq in p.histories()],
            codebook=am.signature(p.meta["config"]),prefix_sha={k:x["sha"]for k,x in p.meta["storage"].items()},
            results={version:result})
        c.write(d/f"i{j:04d}.json",record)
        print(j,p.idx,version,len(plan.rows),round(result["seconds"],3),result["peak"]//2**20,flush=True)
        del plan
    assert j+1==len(c.SPLIT[args.split])
    print("completed",j+1,round(c.cuda()-start,2),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("tag",choices=["B"])
    p.add_argument("part",choices=["A0","N","X","W"])
    p.add_argument("--split",default="stress",choices=["smoke","dev","stress"])
    p.add_argument("--mode",default="remove",choices=["free_H","free","lock","remove"])
    main(p.parse_args())
