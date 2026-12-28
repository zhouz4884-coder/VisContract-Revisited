"""WikiText-2 natural follow-on. Frozen W10 weights. Emit scores only, never text or token IDs."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import json
import time
from dataclasses import replace
import math
import torch
import lckv_ref as ref

SHA_IDS = "dc385631034a86020e382e48921aa52d60c04941a829437294b7c48a442aa429"
SHA_WEIGHT = "6d07eabdbaa1683be0a28d1af9a6495ee3f4201b9d04bd9ab9ac4e831188c9b2"
SHA_REF = "b7ceb9a14faa3ccdc1017c9d9c048588b8218a23140c1957223cea7931508919"
PREFIX = 128
STEPS = 16
METHODS = ("native", "native_strict_suffix", "blocked", "paper_blocked")
SELECT = ("drop16", "drop21", "keep16", "keep21")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def schedule():
    # A label denotes the set of sparse owners. All consumers inherit the owner's rows.
    owners = set(ref.OWNERS)
    return {"full": set(), "thin": owners,
            **{f"drop{i}": {i} for i in ref.OWNERS},
            **{f"keep{i}": owners - {i} for i in ref.OWNERS},
            "repeat": set()}


def support(index, prefix=PREFIX, seed=0):
    # Preserve first and most recent prefix tokens so that the original one-step
    # upward-read convention is unchanged at the first post-prefix query.
    region = list(range(1, prefix-1))
    key = lambda i: hashlib.sha256(f"R7/W10/support/v1/{seed}/{index}/{i}".encode()).digest()
    keep = sorted(sorted(region, key=key)[:math.ceil(len(region)/16)])
    return region, keep


def expand(cache, copies):
    def many(p):
        return replace(p, k=p.k.repeat_interleave(copies, 0), v=p.v.repeat_interleave(copies, 0))
    return replace(cache, pages={s:many(p) for s,p in cache.pages.items()}, batch=cache.batch*copies)


def one(cache, ix):
    def pick(p):
        return replace(p, k=p.k[ix:ix+1], v=p.v[ix:ix+1])
    return replace(cache, pages={s:pick(p) for s,p in cache.pages.items()}, batch=1)


class Batch(ref.W10):
    """One dense, identical-shape computation, masks fixed on the prefix by source."""
    def __init__(self, model, ids, prefix, steps, arms, compensate, seed):
        super().__init__(model.w, model.shape)
        select = torch.tensor([[s in sparse for sparse in arms.values()]
                               for s in ref.OWNERS], dtype=torch.bool)
        base = torch.zeros((len(ids), prefix+steps), dtype=torch.float32)
        for i, j in enumerate(ids):
            region, keep = support(j, prefix, seed)
            base[i, region] = -torch.inf
            base[i, keep] = math.log(len(region)/len(keep)) if compensate else 0.
        extra = torch.where(select[:, None, :, None], base[None, :, None, :], 0.)
        extra = extra.reshape(len(ref.OWNERS), len(ids)*len(arms), prefix+steps).to(self.device)
        self.extra = dict(zip(ref.OWNERS, extra.unbind()))
        self.owner = None

    def _block(self, i, x, pos, pages, shifted):
        self.owner = ref.SOURCE[i]
        return super()._block(i, x, pos, pages, shifted)

    def _attention(self, q, page, positions, shifted):
        mask = self.extra[self.owner].index_select(1, page.positions)
        return super()._attention(q, replace(page, bias=page.bias + mask[:,None,None,:]), positions, shifted)


def stats(output, targets):
    # [examples, actions, suffix_length, vocabulary]. Compute KL on identical histories.
    if not bool(torch.isfinite(output).all()):
        raise ValueError("Nonfinite logits")
    lp = output.log_softmax(-1)
    dense = lp[:, 0]
    refprob = dense.exp()
    nll = -lp.gather(-1, targets[:,None,:,None].expand(-1,lp.size(1),-1,1)).squeeze(-1)
    kl = (refprob[:,None] * (dense[:,None]-lp)).sum(-1)
    top = lp.argmax(-1)
    return torch.stack((nll.mean(2), kl.mean(2), (top == top[:,:1]).float().mean(2),
                        (top == targets[:,None]).float().mean(2)), -1).cpu().tolist()


def compare(control, test):
    v = ref.difference(control, test)
    return {k:round(x,9) if isinstance(x,float) else x for k,x in v.items()}


def physical(net, prefix, suffix, actions, outputs, global_id, compensate, seed):
    """Single-example real gather vs masked gather; retain each owner's original RoPE positions."""
    assert prefix.batch == suffix.size(0) == 1
    region, keep = support(global_id, prefix.length, seed)
    data = {}
    for key in ("full", *SELECT):
        sparse = actions[key]
        assignment = {i: keep for i in sparse}
        trimmed = ref.restrict(prefix, region, assignment, compensate=compensate)
        masked = ref.restrict(prefix, region, assignment, compensate=compensate, compact=False)
        for i in ref.OWNERS:
            expect = ([0]+keep+[prefix.length-1]) if i in sparse else list(range(prefix.length))
            assert trimmed.pages[i].positions.tolist() == expect
        method = "paper" if prefix.mode == "paper" else "sequential"
        compact, c = net.prefill(suffix, trimmed, method=method)
        fullmask, m = net.prefill(suffix, masked, method=method) if sparse else (compact, c)
        assert c.length == m.length == prefix.length + suffix.size(1)
        col = list(actions).index(key)
        data[key] = dict(kv_bytes=trimmed.kv_bytes, aux_bytes=trimmed.aux_bytes,
                         compact_vs_masked=compare(fullmask, compact),
                         masked_vs_batch=compare(fullmask, outputs[:,col]))
    assert data["drop16"]["kv_bytes"] == data["drop21"]["kv_bytes"]
    assert data["keep16"]["kv_bytes"] == data["keep21"]["kv_bytes"]
    return data


@torch.inference_mode()
def evaluate_batch(net, ids, page_indices, articles, methods=METHODS, prefix=PREFIX,
                   compensate=False, seed=0, check=False):
    actions = schedule()
    ids = ids.to(net.device)
    n = len(ids)
    context, query, targets = ids[:,:prefix], ids[:,prefix:-1], ids[:,prefix+1:]
    steps = query.shape[1]
    assert len(page_indices) == len(articles) == n and steps >= 1
    driver = Batch(net, page_indices, prefix, steps, actions, compensate, seed)
    tokens = query.repeat_interleave(len(actions),0)
    reports = [dict(index=j, article=a, results={}) for j,a in zip(page_indices,articles)]
    checks = {}
    start_cache = {}
    native_logits = None
    for scheme in methods:
        method = "native" if scheme == "native_strict_suffix" else scheme
        if method not in start_cache:
            start_cache[method] = net.prefill(context, method=method, last_only=True)[1]
        state = start_cache[method]
        if scheme == "native_strict_suffix":
            state = replace(state, mode="paper")
        # All suffix branches run one token at a time under exactly the same observed history.
        steps_method = "paper" if state.mode == "paper" else "sequential"
        z, final = driver.prefill(tokens, expand(state,len(actions)), method=steps_method)
        assert final.length == prefix+steps
        z = z.view(n,len(actions),steps,-1)
        diff = (z[:,0] - z[:,-1]).abs().amax((1,2)).tolist()
        if max(diff) > 0:
            # Small FP32 CPU tail tiles may accumulate GEMMs in a different order.
            if net.device.type != "cpu" or net.dtype != torch.float32:
                raise RuntimeError(f"Full and duplicate branches disagree: {max(diff)}")
            torch.testing.assert_close(z[:,0], z[:,-1], atol=2e-5, rtol=2e-5)
        if scheme == "native":
            native_logits = z[:,0].clone()
        data = stats(z,targets)
        for j, row in enumerate(reports):
            row.setdefault("duplicate_absmax", {})[scheme] = diff[j]
            row["results"][scheme] = {key: vals for key,vals in zip(actions,data[j]) if key!="repeat"}
            if native_logits is not None and scheme!="native":
                row.setdefault("vs_native", {})[scheme] = compare(native_logits[j:j+1],z[j:j+1,0])
        if check:
            checks[scheme] = physical(net, one(state,0), query[:1], actions, z[:1],
                                      page_indices[0], compensate, seed)
        del final, z
    return reports, checks

def summarize(samples, scheme):
    """Cluster paired differences by article, retaining equal paragraph weights."""
    import numpy as np
    articles = sorted({s["article"] for s in samples})
    group = np.array([articles.index(s["article"]) for s in samples])
    gen = np.random.default_rng(6122811)
    counts = gen.multinomial(len(articles), [1./len(articles)]*len(articles), size=20000)
    weights = counts[:,group].astype(float)
    weights /= weights.sum(1,keepdims=True)
    by = {k:np.array([s["results"][scheme][k] for s in samples]) for k in schedule() if k!="repeat"}
    score = {k:v.mean(0).tolist() for k,v in by.items()}
    def gap(x):
        boot = np.einsum("ij,jk->ik", weights, x[:,:2], optimize=False)
        return dict(nll_kl=x[:,:2].mean(0).tolist(), pointwise95=np.quantile(boot,[.025,.975],axis=0).tolist(),
                    wins_nll=int((x[:,0]>0).sum()), losses_nll=int((x[:,0]<0).sum()))
    effects = {}
    for kind,sign in (("drop",1.),("keep",-1.)):
        pivot = by[kind+"16"]
        for label,others in (("terminal",[21]), ("later",list(range(17,22))),
                             ("earlier",list(range(5))), ("all_private",list(range(5))+list(range(17,22)))):
            refmean = np.mean([by[kind+str(j)] for j in others],axis=0)
            effects[kind+"16_vs_"+label] = gap(sign*(pivot-refmean))
    return dict(paragraphs=len(samples), articles=len(articles), scores=score, effects=effects)


def sync(net):
    if net.device.type == "cuda":
        torch.cuda.synchronize(net.device)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ids", type=Path, default=Path(__file__).with_name("wiki96.ids.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32","bfloat16"])
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=96)
    ap.add_argument("--check-every", type=int, default=0,
                    help="Always check the first example. Optionally check the first item of every n-th batch.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compensate", action="store_true")
    args = ap.parse_args()
    assert args.batch > 0 and args.count > 0 and 0 <= args.start < args.start+args.count <= 96
    assert args.check_every >= 0
    methods = args.methods.split(",")
    assert methods[0] == "native" and set(methods) <= set(METHODS) and len(set(methods)) == len(methods)
    assert not args.out.exists(), "Use a fresh output path"
    assert sha(args.ids) == SHA_IDS and sha(ref.__file__) == SHA_REF
    assert sha(args.model/"model.safetensors") == SHA_WEIGHT, "Wrong W10 file digest"
    raw = json.loads(args.ids.read_bytes())
    ids = torch.tensor(raw["input_ids"], dtype=torch.long)
    assert ids.shape == (96,145) and int(ids.min()) >= 3 and int(ids.max()) < ref.Shape().vocab
    assert len(raw["article"]) == 96 and len(set(raw["article"])) == 60
    assert len({tuple(x[:PREFIX]) for x in raw["input_ids"]}) == 96
    torch.backends.cuda.matmul.allow_tf32 = False
    net = ref.load_model(args.model, args.device, getattr(torch,args.dtype))
    sync(net)
    env = dict(script=sha(__file__), reference=SHA_REF, config=sha(args.model/"config.json"),
               revision=ref.REVISION, weights=SHA_WEIGHT, inputs=SHA_IDS,
               torch=torch.__version__, device=str(net.device), dtype=str(net.dtype),
               methods=methods, batch=args.batch, start=args.start, count=args.count,
               compensate=args.compensate, seed=args.seed, prefix=PREFIX, steps=STEPS,
               columns=["nll_nats","kl_from_same_mode_full","agree_vs_full","top1_accuracy"],
               sparse_owners={k:sorted(s) for k,s in schedule().items()})
    if net.device.type=="cuda":
        env.update(gpu=torch.cuda.get_device_name(net.device), cuda=torch.version.cuda)
        torch.cuda.reset_peak_memory_stats(net.device)
    report = dict(env=env, samples=[], checks={}, timing=[])
    begin = time.perf_counter()
    for b,i in enumerate(range(args.start,args.start+args.count,args.batch)):
        stop = min(i+args.batch, args.start+args.count)
        checking = b==0 or (args.check_every>0 and b%args.check_every==0)
        t = time.perf_counter()
        items, checks = evaluate_batch(net,ids[i:stop],range(i,stop),raw["article"][i:stop],methods,
                                      compensate=args.compensate,seed=args.seed,check=checking)
        sync(net)
        duration = time.perf_counter()-t
        report["timing"].append(dict(index=i, size=stop-i, physical=checking, seconds=duration))
        report["samples"].extend(items)
        if checks:
            report["checks"][str(i)] = checks
        print("batch", i, stop, "physical", checking, "seconds", round(duration,3), flush=True)
    report["elapsed"] = time.perf_counter()-begin
    if net.device.type=="cuda":
        report["peak_allocated"] = torch.cuda.max_memory_allocated(net.device)
    assert len(report["samples"]) == args.count
    report["summary"] = {scheme:summarize(report["samples"],scheme) for scheme in methods}
    payload = (json.dumps(report,allow_nan=False,separators=(",",":"))+"\n").encode()
    with args.out.open("xb") as f:
        f.write(payload)
    print("complete",args.count,"elapsed",round(report["elapsed"],2),"output",sha(args.out))


if __name__ == "__main__":
    main()
