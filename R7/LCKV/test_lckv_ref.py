"""Independent tiny W10 checks. No checkpoint or external source is loaded."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import torch
import torch.nn.functional as F
import lckv_ref as ref


def toy(dtype=torch.float32):
    torch.manual_seed(47)
    cfg = ref.Shape(vocab=103, width=32, ff=64, heads=8, kv_heads=2, dim=4)
    w = {k: (torch.randn(d)*.04 if len(d) == 2 else torch.ones(d)).to(dtype)
         for k, d in cfg.shapes().items()}
    return ref.W10(w, cfg), torch.randint(1,103,(2,16))


def literal(model, ids, released):
    """Different implementation: row lists, left dummy then right trim, no batched masking."""
    cfg = model.shape
    b = len(ids)
    h = cfg.heads
    group = h // cfg.kv_heads
    d = cfg.dim
    pages = {i: [] for i in [0,1,2,3,4,16,17,18,19,20,21]}
    def norm(x, w):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.eps) * w
    result = []
    for t in range(ids.size(1)):
        x = model.w["model.embed_tokens.weight"][ids[:, t]]
        # Independent scalar trigonometry and explicit GQA expansion.
        cs = torch.tensor([math.cos(t / (cfg.theta**(j/(d//2)))) for j in range(d//2)])
        sn = torch.tensor([math.sin(t / (cfg.theta**(j/(d//2)))) for j in range(d//2)])
        def rotate(v):
            u,w = v.chunk(2,dim=-1)
            return torch.cat([u*cs-w*sn,u*sn+w*cs],-1)
        for i in range(22):
            w = model.layer[i]
            a = norm(x, w["input_layernorm"])
            def project(name):
                return F.linear(a,w["self_attn."+name+"_proj"]).view(b,-1,1,d)
            q = rotate(project("q"))
            target = 16 if 5 <= i <= 15 else i
            if i == target:
                pages[i].append((rotate(project("k")), project("v")))
            visible = list(pages[target])
            if i != target and released:
                zero = q.new_zeros((b,cfg.kv_heads,1,d))
                visible.insert(0, (zero, zero))
            if i == target or released:
                visible = visible[:-1]
            if visible:
                k,v = [torch.cat(cols,2).repeat_interleave(group,dim=1) for cols in zip(*visible)]
                y = ((q@k.transpose(-1,-2))/math.sqrt(d)).softmax(-1) @ v
            else:
                y = torch.zeros_like(q)
            x = x + F.linear(y.reshape(b,-1), w["self_attn.o_proj"])
            a = norm(x, w["post_attention_layernorm"])
            x = x + F.linear(F.silu(F.linear(a,w["mlp.gate_proj"])) *
                             F.linear(a,w["mlp.up_proj"]), w["mlp.down_proj"])
        result.append(F.linear(norm(x, model.w["model.norm.weight"]), model.w["lm_head.weight"]))
    return torch.stack(result,dim=1)


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Malformed input accepted")


@torch.inference_mode()
def self_test():
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    torch.set_num_threads(1)
    model, ids = toy()
    def close(a,b):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
        return float((a-b).abs().max())
    report = {}
    for method, fast in [("sequential","blocked"), ("paper","paper_blocked")]:
        expected = literal(model, ids, method == "sequential")
        slow, state = model.prefill(ids, method=method)
        quick, cache = model.prefill(ids, method=fast)
        report[method] = {"literal":close(slow,expected), "blocked":close(quick,slow)}
        assert state.length == ids.shape[1] and set(state.pages) == set(ref.OWNERS)
        for i in state.pages:
            close(cache.pages[i].k, state.pages[i].k)
            close(cache.pages[i].v, state.pages[i].v)
        for cut in [1,5,10,11]:
            a, prefix = model.prefill(ids[:, :cut], method=fast)
            b, suffix = model.prefill(ids[:, cut:], prefix, method=fast)
            close(torch.cat((a,b),1), expected)
            assert prefix.length == cut and suffix.length == 16
    # No future dependence; the default long prefill is not the forced sequential mode.
    altered = ids.clone()
    altered[:, 8:] = (altered[:, 8:] + 1) % model.shape.vocab
    original, _ = model.prefill(ids, method="native")
    changed, _ = model.prefill(altered, method="native")
    close(original[:,:8], changed[:,:8])
    close(original[:,:9], literal(model, ids[:,:9], False))
    short, _ = model.prefill(ids[:,:9], method="native")
    close(short, literal(model, ids[:,:9], True))
    assert float((original[:,:9]-short).abs().max()) > .001
    # Check cuts where the most recent logical token is absent from the compact representation.
    worst = 0.
    for meth in ["blocked","paper_blocked","native"]:
        _, prefix = model.prefill(ids[:,:11], method=meth)
        for selected in ({16:[0,2,6]}, {21:[1,5,8]}, {j:[0,4] for j in ref.OWNERS}):
            for comp in (False, True):
                compact = ref.restrict(prefix, range(11), selected, compensate=comp)
                masked = ref.restrict(prefix, range(11), selected, compensate=comp, compact=False)
                assert compact.length == masked.length == 11 and compact.kv_bytes < masked.kv_bytes
                suffix = "paper" if meth=="paper_blocked" else "sequential"
                a, end = model.prefill(ids[:,11:], masked, method=suffix)
                b, tail = model.prefill(ids[:,11:], compact, method=suffix)
                c, _ = model.prefill(ids[:,11:], compact, method="paper_blocked" if suffix=="paper" else "blocked")
                worst = max(worst,close(a,b),close(a,c))
                for i, keep in selected.items():
                    assert tail.pages[i].positions.tolist() == sorted(keep) + list(range(11,16))
                    assert end.pages[i].positions.tolist() == list(range(16))
        assert ref.restrict(prefix, [1,2], {16:[1,2]}).kv_bytes == prefix.kv_bytes
        rejected(lambda: ref.restrict(prefix,[1,2],{15:[1]}))
        rejected(lambda: ref.restrict(prefix,[1,2],{16:[9]}))
        rejected(lambda: ref.restrict(prefix,[1,2],{16:[]},compensate=True))
    report["compact_masked_max"] = worst
    # Validate synthetic safe tensor format in an isolated local temp directory.
    from safetensors.torch import save_file
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        p = Path(tmp)/"toy.safetensors"
        save_file({name:x.bfloat16() for name,x in model.w.items()},str(p))
        loaded = ref._read_weights(p, model.shape, "cpu", torch.float32)
        for k,v in model.w.items():
            assert torch.equal(v.bfloat16().float(), loaded[k])
    shape = ref.Shape().shapes()
    assert len(shape) == 179 and sum(math.prod(x) for x in shape.values()) == 1088514048
    report["manifest"] = [len(shape), sum(math.prod(x) for x in shape.values())]
    report["torch"] = torch.__version__
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    self_test()
