"""Additional incremental checks; no mutations of any prior runner. B N/C/D use 56 matched slots."""
from pathlib import Path
import argparse,sys,time
import torch
import a9inc as inc
import a9locks as locks
import a9path as base
import a9math as am
import core9 as c


class Bridge(locks.Lock):
    def __init__(self,page,table,label):
        # Populate all actual source tables from this condition, including source 9 in C.
        base.Plan.__init__(self,page)
        assert page.model.tag=="B" and self.S==14 and self.target==24
        self.mode="lock"
        self.label=label
        assert label in ("N","C","D") and table==c.TABLES[label]
        self.versions=[self.table("cell"+name,u) for name,u in zip(locks.CORNERS,table)]
        self.changed=[i for i,(a,b) in enumerate(zip(table[0],table[1]))if a!=b]
        assert self.changed==[12,13]
        self.notes=dict(corners=locks.CORNERS,config=table,changed=self.changed,
            costs=[c.units(page.model.rule["price"],z) for z in table],mode=self.mode,
            held9=label!="C",shared_only_attribution=label!="C")
        self.labels={}
        # Same indices as the original N/X/W runner. The last four nonactive slots become 9+S controls.
        self.group("raw",raw=True)
        self.group("natural")
        self.group("early",layers=self.early)
        self.group("lockQ",query=0)
        self.group("alpha",alpha=0)
        self.group("wrong",query=0,wrong=True)
        self.group("post",layers=self.future)
        self.group("early14",layers=[14])
        self.group("early19",layers=[19])
        self.group("rowQ",query="row")
        self.group("other",layers=[i for i in range(self.target)if self.owner[i]in self.changed])
        self.group("lateQ",query=0)
        self.group("early_with_9",layers=[9,*self.early])
        while (len(self.rows)+1)%8:
            self.add("pad"+str(len(self.rows)),self.versions[0],follow="natural_00")
        self.add("duplicate",self.versions[0])
        assert len(self.rows)==56
        self.equal=[("duplicate","natural_00"),("early_00","natural_00"),("early_10","natural_10"),
                    ("lockQ_00","natural_00"),("alpha_00","natural_00"),("wrong_00","natural_00")]
        self.query_equal=[("early_with_9_00","early_with_9_01"),("early_with_9_10","early_with_9_11"),
                          ("other_00","other_10"),("other_01","other_11")]
        if label!="C":
            self.query_equal.extend((("early_00","early_01"),("early_10","early_11")))
        for cell in locks.CORNERS:
            self.query_equal.extend((("natural_"+cell,"post_"+cell),("natural_"+cell,"lockQ_"+cell)))
            if label!="C":
                self.equal.append(("early_"+cell,"early_with_9_"+cell))
        self.finish()
        self.four_groups={k:[self.ix[name]for name in names] for k,names in self.labels.items()}
        self.extra_targets=[19,29,34]
        self.capture_layers={self.S,self.target}

    def at_target(self,runner,q,alpha,t,m,new,ks,vs,vm,scale):
        if not runner.measure:
            return new
        self.measure_target(runner,q,alpha,m,new,ks,vs,vm,scale)
        first=runner.collect_queries[self.S]
        report={}
        for group in ("natural","early","early_with_9"):
            ids=self.four_groups[group]
            for x in (0,1):
                if group=="early_with_9" or self.label!="C":
                    assert torch.equal(first[ids[x]],first[ids[x+2]])
            cross=locks.condition(q,ks,vs,vm,scale,ids)
            M=new[ids]
            H=cross[1]-cross[0]-(M[1]-M[0])
            rhs=M[3]-M[2]-(cross[1]-cross[0])
            v=locks.residual_stats(M,H,rhs)
            v.update(arrival_00_01=float((q[ids[0]]-q[ids[2]]).norm()),
                     arrival_10_11=float((q[ids[1]]-q[ids[3]]).norm()),
                     first_00_01=float((first[ids[0]]-first[ids[2]]).norm()),
                     first_10_11=float((first[ids[1]]-first[ids[3]]).norm()))
            if group=="early_with_9"or (group=="early" and self.label!="C"):
                assert float(rhs.abs().max())<.002
            report[group]=v
        runner.trace["local"]=report
        return new


@torch.inference_mode()
def run(args):
    import engine4 as e
    assert args.tag in ("B","E","N","M")
    assert args.part in ("A1","A0") or args.tag=="B" and not args.free
    assert args.part!="A0" or not args.free
    assert all(k in ("qu33","qcredit","cal","qjoint_rate") for k in args.bases.split(","))
    assert not args.every or (args.part=="A1"and args.free)
    locked=inc.ready(c)if args.part in ("N","C","D")else None
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    d=Path(args.job)
    assert not d.exists()
    m=e.Model(args.tag)
    d.mkdir()
    origin=Path("../R6")/("Price"+("Fix" if args.tag=="B" else "")+args.tag)/"env.json"
    prev=c.read(origin)
    assert prev["prior"]==m.rule
    versions=args.bases.split(",")if args.part=="A1"else ["A0" if args.part=="A0"else "lock"]
    env=c.stamp(m,__file__)
    env.update(inc=c.digest(inc.__file__),legacy=c.digest(base.__file__),math=c.digest(am.__file__),
        locks=c.digest(locks.__file__),forecast=locked,origin=c.digest(origin),part=args.part,split_name=args.split,
        variants=versions,autonomous=args.free,every_step=args.every,removal=False,
        uuid=str(torch.cuda.get_device_properties(0).uuid),input_order=c.SPLIT[args.split],
        torch_tf32=False,dialog=c.digest(Path(e.__file__).parent/"dialog_io.py"),incremental=True,
        precision="BF16 incumbent plus FP32 deltas, FP64 endpoint divergences")
    c.write(d/"env.json",env)
    t0=c.cuda()
    for j,p in enumerate(c.pages(m,args.split)):
        item=dict(index=p.idx,src=p.src,qids=[q["id"]for q in p.qs],N=p.N,s=p.s,start=p.start,
                  teacher=am.signature(p.teacher()),fixed_histories=[am.signature(seq)for seq in p.histories()],
                  codebook=am.signature(p.meta["config"]),prefix_sha={k:v["sha"]for k,v in p.meta["storage"].items()},
                  results={})
        torch.cuda.reset_peak_memory_stats()
        for k in versions:
            t=c.cuda()
            if args.part=="A1":
                plan=base.Paths(p,k)
            elif args.part=="A0":
                plan=base.Cross(p,prev["policy"]["measures"]["joint"])
            else:
                plan=Bridge(p,c.TABLES[args.part],args.part)
            z=inc.evaluate(plan,e,args.free,args.every,j==0)
            z.update(seconds=c.cuda()-t,peak=int(torch.cuda.max_memory_allocated()))
            item["results"][k]=z
            print(j,p.idx,k,len(plan.rows),round(z["seconds"],2),z["peak"]//2**20,flush=True)
            del plan
        c.write(d/f"i{j:04d}.json",item)
    assert j+1==len(c.SPLIT[args.split])
    print("completed",j+1,round(c.cuda()-t0,3))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    cli=argparse.ArgumentParser()
    cli.add_argument("job")
    cli.add_argument("tag",choices=["B","N","M","E"])
    cli.add_argument("part",choices=["A1","A0","N","C","D"])
    cli.add_argument("--split",choices=["dev","stress","smoke"],default="dev")
    cli.add_argument("--free",action="store_true")
    cli.add_argument("--every",action="store_true")
    cli.add_argument("--bases",default="qu33,qcredit")
    run(cli.parse_args())
