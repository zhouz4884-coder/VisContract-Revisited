"""R8 diagnostic. Freeze joint-KL row counts, DivPrune order, V, all but S's image K.
No true answers are used. Only the explicitly marked oracle branches can see paired full queries.
Run at the R8 root with PYTHONPATH including '.'. No external dependencies beyond the R8 stack.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys
import time

import torch

RANK = 8
SHRINK = .10
# The two guide branches are independent full-cache runs, each forced onto the corresponding
# intervention's own trajectory. Never score them as autonomous answer generators.
GUIDES = {"guide_q":"oracle_q", "guide_m":"oracle_m"}
ARMS = ("full", "joint", "fit", "temp", "mean", "writer", "negative", "last",
        "oracle_q", "guide_q", "oracle_m", "guide_m", "joint_fp", "duplicate")
REPORT = tuple(k for k in ARMS if k not in GUIDES and k != "duplicate")
DRIFT = ("joint","fit","temp","mean","writer","negative","last")
METRICS = ("q_mse", "score_mse", "visual_kl", "m_mse", "alpha_mae")
DENSE = {"full", *GUIDES}


def logsum(x):
    return x.logsumexp(-1, keepdim=True)


def dot(q, k, scale):
    # [batch, query heads, T, D] @ [batch, KV heads, L, D], contiguous GQA ordering.
    b,h,t,d = q.shape
    g = k.shape[1]
    assert h % g == 0 and k.shape[-1] == d
    x = q.float().reshape(b,g,h//g*t,d)
    return (x @ k.float().transpose(-1,-2) * scale).reshape(b,h,t,k.shape[-2])


def mix(prob, v):
    b,h,t,n = prob.shape
    g = v.shape[1]
    return (prob.reshape(b,g,h//g*t,n) @ v.float()).reshape(b,h,t,v.shape[-1])


def conditional(q, donor, k, v, mask, s, e, scale):
    """Replace p(image position | image) only. Keep the branch's text scores and visual mass."""
    z = dot(q,k,scale) + mask.float()
    old = z[...,s:e]
    w = dot(donor,k[:,:,s:e],scale)
    z[...,s:e] = w - logsum(w) + logsum(old)
    return mix(z.softmax(-1),v).transpose(1,2).to(q.dtype)


def fit(samples, rank=RANK, shrink=SHRINK):
    """One low rank map per physical KV head. Equal pages, then equal reader/head/time.
    Each sample has [2, kv, readers, grouped query heads * teacher steps, dim].
    The two states are full and joint-KL. No test records enter this function.
    """
    heads = samples[0].shape[1]
    dim = samples[0].shape[-1]
    assert all(x.shape[0] == 2 and x.shape[1] == heads and x.shape[-1] == dim for x in samples)
    def solve(writer):
        xs, ys, mx, my = [], [], [], []
        for pair in samples:
            pair = pair.double().cpu()
            if writer:
                pair = pair[:,:,:1]
            y, x = pair.flatten(2,3).unbind(0)
            delta = y - x
            mx.append(x.mean(1))
            my.append(delta.mean(1))
            weight = (len(samples) * x.shape[1]) ** -.5
            xs.append(x*weight)
            ys.append(delta*weight)
        x, y = torch.cat(xs,1), torch.cat(ys,1)
        gram = x.transpose(-1,-2) @ x
        energy = gram.diagonal(dim1=-2,dim2=-1).sum(-1)
        assert (energy > 0).all() and torch.isfinite(energy).all()
        ridge = (shrink * energy / dim).view(-1,1,1)
        L = torch.linalg.cholesky(gram + ridge * torch.eye(dim,dtype=x.dtype))
        C = torch.linalg.solve_triangular(L, x.transpose(-1,-2) @ y, upper=False)
        U, sigma, Vh = torch.linalg.svd(C, full_matrices=False)
        A = torch.linalg.solve_triangular(L.transpose(-1,-2), U[:,:,:rank], upper=True)
        B = (sigma[:,:rank,None] * Vh[:,:rank]).transpose(1,2)
        # Balance factors to avoid squandering dynamic range when storing them in BF16.
        scale = (B.norm(dim=1,keepdim=True) / A.norm(dim=1,keepdim=True).clamp_min(1.e-20)).clamp_min(1.e-20).sqrt()
        params = (A*scale,B/scale)
        mu = torch.stack(mx).mean(0)
        residual = torch.stack(my).mean(0)
        mean = ((mu/(mu.square().sum(-1,keepdim=True)+ridge[:,0]))[:,:,None],residual[:,:,None])
        temp = (1+(x*y).sum((1,2))/energy).clamp(.5,1.5)
        return params,mean,temp
    factors,mean,temp = solve(False)
    writer = solve(True)[0]
    weights = dict(fit=factors,mean=mean,temp=(temp,),writer=writer)
    for name,params in weights.items():
        weights[name] = tuple(p.contiguous().to(torch.bfloat16) for p in params)
        assert all(torch.isfinite(p).all() for p in weights[name])
    return weights


def corrected(keys, weights):
    """Row-vector convention Qc W ~= Qf-Qc. W=A B^T, K' = K + (K-mean K) B A^T."""
    x = keys.float()
    z = x - x.mean(1,keepdim=True)
    tables = {}
    for name, params in weights.items():
        if name=="temp":
            delta = (params[0].float()[:,None,None]-1)*z
        else:
            A,B = params
            delta = (z @ B.float()) @ A.float().transpose(1,2)
        tables[name] = (x+delta).to(keys.dtype)
        if name == "fit":
            tables["negative"] = (x-delta).to(keys.dtype)
    return tables


def key_stats(q,K,V,M,s,end,scale):
    """Same forced history. Compare every live reader to the dense teacher, in FP32."""
    z = dot(q,K,scale) + M.float()
    zz = z[...,s:end]
    lp = zz.log_softmax(-1)
    prob = lp.exp()
    alpha = (logsum(zz)-logsum(z)).exp()
    mu = mix(prob,V[:,:,s:end])
    def distance(x):
        return (x-x[:1]).square().mean((1,2,3))
    kl = (prob[:1]*(lp[:1]-lp)).sum(-1).clamp_min(0).mean((1,2))
    centered = zz - zz.mean(-1,keepdim=True)
    return torch.stack([distance(q.float()), distance(centered), kl, distance(mu),
                        (alpha-alpha[:1]).abs().mean((1,2,3))],1)


class Intervention:
    """Mixed in ahead of engine4.Read. Capture, then rotate one K table reused by all its readers."""
    def __init__(self, p, rows, ordering, tables, calibration=False):
        self.labels = ("full","joint") if calibration else ARMS
        super().__init__(p,[[] for _ in self.labels])
        self.lookup = {k:i for i,k in enumerate(self.labels)}
        self.calibration = calibration
        self.source = p.model.rule["sources"]["global"][-1]
        self.owner = p.model.rule["owner"]
        self.readers = [i for i,o in enumerate(self.owner) if o == self.source]
        self.saved = {}
        self.observe = 0
        self.stats = {}
        self.s, self.end = p.end-p.n, p.end
        self.dev = p.idx.device
        assert rows["cal"][self.source] == p.n == rows["last"][self.source]
        assert torch.equal(p.idx, torch.arange(self.s, p.end, device=self.dev))
        assert self.readers[0] == self.source and len(self.readers)>1
        B = len(self.labels)
        base = p.blocks[self.source][0][0,:,self.s:]
        self.shared_keys = torch.stack([tables.get(k,base) for k in self.labels])
        assert self.shared_keys.shape[0] == B
        idx = torch.as_tensor(ordering,device=self.dev,dtype=torch.long)
        assert idx.numel()==p.n and torch.equal(idx.sort().values,torch.arange(p.n,device=self.dev))
        order = torch.empty_like(idx)
        order[idx] = torch.arange(p.n,device=self.dev)
        counts = [([p.n]*len(rows["cal"]) if k in DENSE else rows["last"] if k=="last" else rows["cal"])
                  for k in self.labels]
        count = torch.tensor(counts,device=self.dev,dtype=torch.long).T
        visible = order[None,None,:] < count[:,:,None]
        self.bias = torch.zeros(visible.shape,device=self.dev,dtype=base.dtype).masked_fill_(~visible,-torch.inf)
        assert torch.equal(visible.sum(-1),count)

    def __call__(self, mod, q, k, v, attention_mask=None, **kw):
        i = self.p.model.layers.get(id(mod))
        if i is None:
            return e.ORIG(mod,q,k,v,attention_mask,**kw)
        assert i == len(self.seen) and k.size(2) == self.history+q.size(2)
        self.seen.append(i)
        b,h,t,d = q.shape
        own = self.owner[i]
        assert self.p.blocks[i] is self.p.blocks[own]
        ak,av = self.p.blocks[own]
        K = torch.cat([ak.expand(b,-1,-1,-1), k],2)
        V = torch.cat([av.expand(b,-1,-1,-1), v],2)
        M = q.new_zeros((b,1,t,K.size(2)))
        if t>1:
            M[:,:,:,-t:] = q.new_full((t,t),-torch.inf).triu_(1)
        M[...,self.s:self.end] = self.bias[own][:,None,None,:]
        kw.pop("is_causal",None)
        if own != self.source:
            return e.ORIG(mod,q,K,V,M,is_causal=False,**kw)
        K[:,:,self.s:self.end] = self.shared_keys
        if self.calibration:
            # Only the query predicting the current teacher token. No test-time questions.
            self.saved[i] = q[:,:,-1].reshape(b,k.shape[1],h//k.shape[1],d).clone()
            return e.ORIG(mod,q,K,V,M,is_causal=False,**kw)
        ind = self.lookup
        if self.observe:
            w = self.observe
            self.stats[i] = key_stats(q[:,:,-w:],K,V,M[:,:,-w:],self.s,self.end,kw["scaling"])
        # Only oracle_q borrows dense Q (all keys, text included). Its guide sees identical history.
        q2 = q.clone()
        q2[ind["oracle_q"]] = q[ind["guide_q"]]
        out,attn = e.ORIG(mod,q2,K,V,M,is_causal=False,**kw)
        # Arithmetic control: joint_fp uses its own queries under the exact same FP32 formula.
        ix = [ind["oracle_m"],ind["joint_fp"]]
        refs = [ind["guide_m"],ind["joint_fp"]]
        y = conditional(q[ix],q[refs],K[ix],V[ix],M[ix],self.s,self.end,kw["scaling"])
        out = out.clone()
        out[ix] = y
        return out,attn

    def calibrate(self):
        assert self.calibration
        x = self.p.suffix
        cache = None
        history = 0
        samples = []
        for _ in range(4):
            logits,cache = self.forward(x,cache,history)
            assert list(self.saved) == self.readers
            samples.append(torch.stack([self.saved[i] for i in self.readers],2))
            history += x.size(1)
            top = int(logits[0,-1].argmax())
            if top in self.p.model.ends:
                break
            x = x.new_tensor([[top]])
        return torch.cat(samples,3).cpu(),len(samples)

    def free(self):
        self.observe = 0
        x = self.p.suffix
        cache,history = None,0
        end = x.new_tensor(self.p.model.ends)
        live = [self.lookup[k] for k in REPORT]
        done = torch.zeros(len(self.labels),dtype=torch.bool,device=self.dev)
        values = []
        for j in range(24):
            z,cache = self.forward(x,cache,history)
            if j == 0:
                first = z[:,0].clone()
                assert torch.equal(first[self.lookup["joint"]],first[-1])
                assert all(torch.equal(first[0],first[self.lookup[k]]) for k in GUIDES)
                assert torch.isfinite(first).all()
            history += x.size(1)
            tokens = z[:,0].argmax(-1)
            for guide,student in GUIDES.items():
                tokens[self.lookup[guide]] = tokens[self.lookup[student]]
            values.append(tokens)
            done |= (tokens[:,None] == end).any(-1)
            if bool(done[live].all()):
                break
            x = tokens[:,None]
        seq = torch.stack(values,1).tolist()
        assert seq[self.lookup["joint"]]==seq[-1]
        assert all(seq[self.lookup[k]]==seq[self.lookup[a]] for k,a in GUIDES.items())
        pred = {name:self.p.model.answer(seq[self.lookup[name]]) for name in REPORT}
        return pred, first

    def forced(self, pred):
        ids = pred["full"]["ids"]
        steps = min(4,len(ids)+int(pred["full"]["eos"]))
        assert steps >= 1
        x = self.p.suffix
        if steps>1:
            x = torch.cat([x,x.new_tensor([ids[:steps-1]])],1)
        self.observe = steps
        z,_ = self.forward(x,last=steps)
        self.observe = 0
        assert torch.isfinite(z).all()
        assert torch.equal(z[self.lookup["joint"]],z[-1])
        assert all(torch.equal(z[0],z[self.lookup[k]]) for k in GUIDES)
        assert list(self.stats)==self.readers
        effect = e.kl(z).tolist()
        matrices = torch.stack([self.stats[i] for i in self.readers])
        assert torch.isfinite(matrices).all()
        metrics = matrices.cpu().tolist()
        top = z[0].argmax(-1).tolist()
        hit = top[:min(4,len(ids))]==ids[:steps]
        if steps>len(ids):
            hit = hit and top[-1] in self.p.model.ends
        return dict(steps=steps,teacher_top=hit,kl={k:effect[self.lookup[k]] for k in REPORT},
                    readers={str(r):{k:metrics[j][self.lookup[k]] for k in DRIFT}
                             for j,r in enumerate(self.readers)})


def prepare_page(model, image, source, style, reference, weights=None):
    # Strictly image + fixed style. Test suffix is bound only after corrected K is constructed.
    p,emb,blank = visual.capture(model,image,source,style)
    order = plan.maxmin(plan.unitgram(emb.cpu().numpy()))
    rows,fee = plan.layouts(model.rule,reference["policy"]["measures"],p.n)
    sid = model.rule["sources"]["global"][-1]
    assert p.m == (p.n+15)//16 and rows["cal"][sid]==p.n
    keys = p.blocks[sid][0][0,:,p.end-p.n:p.end]
    tables = {} if weights is None else corrected(keys,weights)
    price = model.rule["price"]
    for kind in ["cal","last"]:
        assert sum(u*t for u,t in zip(rows[kind],price))==fee
    # This is a matched mask experiment, not an independent file timing experiment.
    return p,blank,rows,order,tables,int(fee)


def stamp(weights):
    h = hashlib.sha256()
    sizes = {}
    for name in sorted(weights):
        h.update(name.encode())
        sizes[name] = 0
        for t in weights[name]:
            h.update(t.view(torch.uint8).numpy().tobytes())
            sizes[name] += t.numel()*t.element_size()
    return h.hexdigest(),sizes


def collect(model, reference, Reader):
    keys = reference["cal"]
    assert len(keys)==12 and len({k["src"] for k in keys})==12
    records,samples = [],[]
    for i,r in enumerate(e.iterate("dev",0,12)):
        assert r["source"]==keys[i]["src"] and r["qid"]==keys[i]["qid"]
        p,blank,rows,order,tables,fee = prepare_page(model,r["image"],r["source"],r["style"],reference)
        visual.bind(model,p,blank,r)
        ctl = Reader(p,rows,order,tables,calibration=True)
        vec,n = ctl.calibrate()
        assert torch.isfinite(vec).all()
        samples.append(vec)
        records.append(dict(src=r["source"],qid=r["qid"],steps=n,N=p.n,cal=rows["cal"],fee=fee))
        del ctl,p,blank
    assert len(records)==12
    weights = fit(samples)
    signature,sizes = stamp(weights)
    return {n:tuple(t.to("cuda") for t in vals) for n,vals in weights.items()},dict(
        pages=records,fit_sha=signature,coefficient_bytes=sizes,temp=weights["temp"][0].float().tolist())


@torch.inference_mode()
def run(args):
    global e,visual,plan
    import engine4 as e
    import visual
    import position_plan as plan
    class Reader(Intervention,e.Read):
        pass
    dest = Path(args.job)
    assert not dest.exists()
    assert args.tag in ("B","E","N","M") and 1 <= args.count <= 96
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = e.Model(args.tag)
    origin = visual.origin(model.tag)
    reference = json.loads(origin.read_bytes())
    assert model.rule==reference["prior"]
    files = {e.SETS[t][0]+s:e.digest(e.SETS[t][0]+s) for t in ["doc","dev"] for s in [".zip",".json"]}
    assert files[e.SETS["dev"][0]+".zip"]==reference["calset"]
    assert files[e.SETS["dev"][0]+".json"]==reference["questions"]
    t0 = time.perf_counter()
    print("calibrate",model.tag,flush=True)
    weights,cal = collect(model,reference,Reader)
    torch.cuda.synchronize()
    secs = time.perf_counter()-t0
    sid = model.rule["sources"]["global"][-1]
    readers = [i for i,u in enumerate(model.rule["owner"]) if u==sid]
    dest.mkdir(exist_ok=False)
    env = dict(model.env)
    env.update(script=e.digest(__file__),argv=sys.argv,arms=list(ARMS),report=list(REPORT),metrics=list(METRICS),
               drift=list(DRIFT),oracle_guides=GUIDES,source=sid,consumers=readers,rank=RANK,shrink=SHRINK,
               solver=e.digest("tight_plan.py"),position_plan=e.digest(plan.__file__),visual=e.digest(visual.__file__),
               origin=e.digest(origin),files=files,count=args.count,calibration=cal,calibration_s=secs)
    e.write(dest/"env.json",env)
    print("ready",round(secs,2),cal["coefficient_bytes"],flush=True)
    avoid = {r["src"] for r in reference["cal"]}
    seen = set()
    start = time.perf_counter()
    for i,r in enumerate(e.iterate("doc",0,args.count)):
        assert r["ix"]==i and r["source"] not in avoid | seen
        seen.add(r["source"])
        p,blank,rows,order,tables,fee = prepare_page(model,r["image"],r["source"],r["style"],reference,weights)
        ctrl = Reader(p,rows,order,tables)
        feed = visual.bind(model,p,blank,r)
        native = model.native(feed) if i%12==0 else None
        answers,first = ctrl.free()
        if i==0:
            again,test = ctrl.free()
            assert torch.equal(first,test) and answers==again
        forced = ctrl.forced(answers)
        first_kl = e.kl(first).tolist()
        rec = dict(qid=r["qid"],src=p.src,index=i,inputs=e.info(p),order=order,rows=rows["cal"],
                   prior_rows=rows["last"],fee=fee,native=native,answers=answers,forced=forced,
                   first={name:first_kl[ctrl.lookup[name]] for name in REPORT},repeat=i==0,duplicate=True)
        e.write(dest/f"i{i:04d}.json",rec)
        print(i+1,round(time.perf_counter()-start,3),torch.cuda.max_memory_allocated()//2**20,flush=True)
        del p,blank,tables,ctrl,first,feed
    assert len(seen)==args.count
    print("completed",len(seen),flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser()
    cli.add_argument("job")
    cli.add_argument("tag",choices=("B","E","N","M"))
    cli.add_argument("--count",type=int,default=96)
    run(cli.parse_args())
