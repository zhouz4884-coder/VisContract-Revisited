"""Separate numerical test. Single unpadded reference vs same 56-slot grid at two lengths.
Restore a full post-layer hidden row from the identical input/encoding only; not an oracle experiment.
"""
import time,sys,json,argparse
from pathlib import Path
import torch
import a9inc as inc
import a9locks as locks
import a9math as am
import core9 as c

WATCH=(0,1,14,19,24,29,34)
SLOTS=("full","00","10","01","11")


def get_state(o):
    return o[0] if isinstance(o,tuple)else o


def replace_state(o,y):
    return (y,*o[1:]) if isinstance(o,tuple)else y


def distance(a,b):
    assert a.shape==b.shape and a.ndim>=3
    d=(a.float()-b.float()).abs().flatten(2)
    l=d[:,-1].amax(1)
    peak=d.amax((1,2))
    rest=d[:,:-1].amax((1,2))
    rows=d.amax(2)
    pos=rows.argmax(1)
    return am.finite_array(torch.stack([peak,rest,l,d.square().mean((1,2)).sqrt(),pos,(rows>0).sum(1)],1))


def serial(p,e,x,table):
    import c9math as cm
    entries={}
    class Single(cm.Capture):
        def __call__(self,mod,q,k,v,attention_mask=None,**kw):
            z,w=super().__call__(mod,q,k,v,attention_mask,**kw)
            i=p.model.layers.get(id(mod))
            if i in WATCH:
                entries[f"q{i}"]=q.transpose(1,2).contiguous().clone()
                entries[f"out{i}"]=z.contiguous().clone()
                if i<=1:
                    entries[f"k{i}"]=k.transpose(1,2).contiguous().clone()
                    entries[f"v{i}"]=v.transpose(1,2).contiguous().clone()
            return z,w
    def hook(i):
        def cb(mod,args,output):
            y=get_state(output)
            assert y.ndim==3 and y.shape[:2]==x.shape
            entries[f"h{i}"]=y.clone()
        return cb
    traces=[]
    logits=[]
    handles=[p.model.lm.layers[i].register_forward_hook(hook(i))for i in (0,1)]
    try:
        for layout in [None,*table]:
            entries={}
            reader=Single(p,p.layout(layout))
            u=reader.run(x,1)
            logits.append(u[0])
            traces.append(entries)
    finally:
        for h in handles:h.remove()
    assert len(traces)==5 and all(len(u)==20 for u in traces)
    return torch.stack(logits),{k:torch.cat([z[k] for z in traces]) for k in traces[0]}


def trial(p,e,seq,table,fixed):
    L=len(seq)
    x=torch.tensor([seq],device=p.full[0][0].device,dtype=torch.long)
    teacher,records=serial(p,e,x,table)
    plan=inc.setup_controls(locks.Lock(p,table,"lock"))
    runner=inc.IncRunner(plan,e)
    slots=[0]+plan.four_groups["raw"]
    rows={}
    widths={}
    traces={}
    def run(key,width,patch=None,kind=None):
        runner.width=width
        runner.measure=False
        b=runner.size
        assert p.start+width+24<p.model.rule["window"]
        runner.padding=torch.full((b,),width-L,dtype=torch.long,device=x.device)
        runner.padmask=torch.zeros(b,width,device=x.device,dtype=p.full[0][0].dtype)
        runner.padmask[:,:width-L]=-torch.inf
        tok=torch.nn.functional.pad(x,(width-L,0),value=2).expand(b,-1).contiguous()
        observed={}
        def watch(i,q,z,k,v):
            if i in WATCH and (patch is None or i in (14,24)):
                observed[f"q{i}"]=q[slots,:,-L:].transpose(1,2).contiguous()
                observed[f"out{i}"]=z[slots,-L:].contiguous()
                if i<=1:
                    observed[f"k{i}"]=k[slots,:,-L:].transpose(1,2).contiguous()
                    observed[f"v{i}"]=v[slots,:,-L:].transpose(1,2).contiguous()
            return z
        def hook(i):
            def cb(mod,inputs,output):
                y=get_state(output)
                assert y.shape[:2]==(b,width)
                orig=y[slots,-L:].clone()
                observed[f"h{i}"]=orig
                if patch==i:
                    ref=records[f"h{i}"]
                    # Restrict replacement to genuine suffix positions, never touch left padding.
                    out=y.clone()
                    if kind=="last":
                        out[slots,-1:]=ref[:,-1:]
                    elif kind=="history":
                        out[slots,-L:-1]=ref[:,:-1]
                    elif kind=="all":
                        out[slots,-L:]=ref
                    elif kind=="self":
                        out[slots,-L:]=orig
                    else:
                        raise ValueError(kind)
                    observed["write"]=out[slots,-L:].clone()
                    return replace_state(output,out)
            return cb
        handles=[p.model.lm.layers[i].register_forward_hook(hook(i)) for i in (0,1)]
        runner.observer=watch
        try:
            logits,_=runner.forward(tok,None,0)
        finally:
            runner.observer=None
            for h in handles:h.remove()
        if patch is not None:
            after=observed.pop("write")
            ref=records[f"h{patch}"]
            orig=observed[f"h{patch}"]
            assert torch.equal(after[:,-1:],ref[:,-1:] if kind in ("all","last") else orig[:,-1:])
            assert torch.equal(after[:,:-1],ref[:,:-1] if kind in ("all","history") else orig[:,:-1])
        else:
            assert torch.equal(logits[slots[1:]],logits[plan.four_groups["natural"]])
        z=logits[slots]
        if key=="sham":
            assert torch.equal(z,rows["batch"])
        rows[key]=z
        widths[key]=width
        traces[key]={k:distance(records[k],v)for k,v in observed.items()}
    standard=max(128,L) if fixed else L
    run("batch",standard)
    run("sham",standard,0,"self")
    if fixed and L!=standard:
        run("unpadded_batch",L)
    for i in (0,1):
        for method in ("all","last","history"):
            run(f"restore_{i}_{method}",standard,i,method)
    result={}
    for name,z in {"solo":teacher,**rows}.items():
        kl=(teacher.double().softmax(-1)*(teacher.double().log_softmax(-1)-z.double().log_softmax(-1))).sum(-1)
        result[name]=dict(width=widths.get(name,L),table=inc.calc4(z[0],z[1:]),
                         pinned_teacher=inc.calc4(teacher[0],z[1:]),sha=[inc.digest_tensor(y)for y in z],
                         paired_kl=am.finite_array(kl),absmax=am.finite_array((teacher-z).abs().amax(1)),
                         top=z.argmax(-1).tolist(),intermediates=traces.get(name,{}))
    return dict(history=am.signature(seq),length=L,conditions=result)


@torch.inference_mode()
def main(args):
    import engine4 as e
    import c9math as cm
    assert args.tag=="B"
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    forecast=inc.ready(c)
    m=e.Model(args.tag)
    d=Path(args.job);d.mkdir(exist_ok=False)
    table=c.TABLES[args.part]
    c.write(d/"env.json",dict(**c.stamp(m,__file__),split_name=args.split,part=args.part,forecast=forecast,
       inc=c.digest(inc.__file__),base_runner=c.digest(inc.base.__file__),locks=c.digest(locks.__file__),
       formulas=c.digest(cm.__file__),math=c.digest(am.__file__),slots=list(SLOTS),tables=table,watch=WATCH,
       metrics=["absmax","earlier_absmax","last_absmax","rms","peak_at","differing_positions"]))
    t0=c.cuda()
    for j,p in enumerate(c.pages(m,args.split)):
        t=c.cuda()
        records=[trial(p,e,seq,table,jj==1)for jj,seq in enumerate(p.histories())]
        elapsed=c.cuda()-t
        c.write(d/f"i{j:04d}.json",dict(index=p.idx,src=p.src,qids=[q["id"]for q in p.qs],turns=records,
           N=p.N,s=p.s,seconds=elapsed,peak=int(torch.cuda.max_memory_allocated())))
        print(j,p.idx,round(elapsed,3),flush=True)
    assert j+1==len(c.SPLIT[args.split])
    print("completed",j+1,round(c.cuda()-t0,2),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("tag",choices=["B"])
    parser.add_argument("part",choices=["N","X","W"])
    parser.add_argument("--split",choices=["stress","dev","smoke"],default="stress")
    main(parser.parse_args())
