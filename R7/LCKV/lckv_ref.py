"""Offline reference for the pinned TinyLlama LCKV W10-ft-250b checkpoint.

No remote imports or pickle. The default step follows the released indexed-cache + FA2
mask semantics using explicit FP32 attention. The paper path is a separate control.
Unpadded batches share one logical position axis. Never infer time from compact KV size.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F

REVISION = "28759c8c468bcd9398be648f00e460839ffb8d02"
SOURCE = tuple(range(5)) + (16,) * 12 + tuple(range(17, 22))
OWNERS = tuple(sorted(set(SOURCE)))
N_LAYERS = 22
PASSES = 9
METHODS = ("sequential", "blocked", "native", "paper", "paper_blocked")


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


@dataclass(frozen=True)
class Shape:
    vocab: int = 32000
    width: int = 2048
    ff: int = 5632
    heads: int = 32
    kv_heads: int = 4
    dim: int = 64
    eps: float = 1e-5
    theta: float = 10000.0
    limit: int = 2048

    def shapes(self):
        h, d, f = self.width, self.dim, self.ff
        _require(self.heads*d == h and self.heads % self.kv_heads == 0 and d % 2 == 0, "GQA shape")
        specs = {"model.embed_tokens.weight": (self.vocab, h), "lm_head.weight": (self.vocab, h),
                 "model.norm.weight": (h,)}
        for i in range(N_LAYERS):
            prefix = f"model.layers.{i}."
            dims = {"input_layernorm": (h,), "post_attention_layernorm": (h,),
                    "self_attn.q_proj": (h, h), "self_attn.o_proj": (h, h),
                    "mlp.gate_proj": (f, h), "mlp.up_proj": (f, h), "mlp.down_proj": (h, f)}
            if i in OWNERS:
                dims.update({f"self_attn.{k}_proj": (self.kv_heads*d, h) for k in ("k", "v")})
            specs.update({prefix + name + ".weight": dims[name] for name in dims})
        return specs


@dataclass(frozen=True)
class Page:
    k: torch.Tensor          # [batch, kv_heads, retained, dim], after RoPE
    v: torch.Tensor
    positions: torch.Tensor  # [retained], absolute position in the original input
    bias: torch.Tensor       # [retained], FP32 additive logits mask or compensation

    @property
    def kv_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.k, self.v))


@dataclass(frozen=True)
class Cache:
    length: int              # next absolute position, including all removed tokens
    pages: Mapping[int, Page]
    mode: str                # "released" or "paper"
    batch: int

    @property
    def kv_bytes(self):
        return sum(row.kv_bytes for row in self.pages.values())

    @property
    def aux_bytes(self):
        # Tensor payload only. Count actual shared backing storage once.
        seen = {}
        for page in self.pages.values():
            for t in (page.positions, page.bias):
                a = t.untyped_storage()
                seen[(t.device, a.data_ptr())] = a.nbytes()
        return sum(seen.values())

    @property
    def counts(self):
        return {s: p.k.shape[-2] for s, p in self.pages.items()}


def _intlist(seq):
    if torch.is_tensor(seq):
        _require(seq.ndim == 1, "Positions must be 1D")
        seq = seq.detach().cpu().tolist()
    from operator import index
    vals = [index(i) for i in seq]
    _require(len(vals) == len(set(vals)), "Repeated positions")
    return vals


@torch.inference_mode()
def restrict(cache, positions, keep_by_owner, *, compensate=False, compact=True):
    """Thin specified prefix positions. All arguments are absolute, including the retained subsets.

    Unlisted owners and positions outside the eligible region are untouched. This operation
    creates a new cache. compact=False keeps all tensors and masks excluded rows for a control.
    Never use a second overlapping restriction on an already thinned region.
    """
    eligible = set(_intlist(positions))
    _require(eligible and min(eligible) >= 0 and max(eligible) < cache.length, "Invalid eligible region")
    _require(set(keep_by_owner) <= set(OWNERS), "Expected producer IDs, not shared reader IDs")
    out = dict(cache.pages)
    for owner, ids in keep_by_owner.items():
        keep = set(_intlist(ids))
        _require(keep <= eligible, "Retained positions outside the eligible region")
        _require(keep or not compensate, "Empty support has no count compensation")
        p = cache.pages[owner]
        pos = p.positions.detach().cpu().tolist()
        _require(eligible <= set(pos), "Requested a previously removed position")
        ix = {a: t for t, a in enumerate(pos)}
        dev = p.k.device
        eligible_ix = torch.tensor([ix[a] for a in eligible], dtype=torch.long, device=dev)
        _require(bool((p.bias.index_select(0, eligible_ix) == 0).all()), "Overlapping restriction")
        if eligible == keep:
            continue
        order = [j for j, u in enumerate(pos) if u not in eligible or u in keep]
        bias = p.bias.clone()
        if compensate:
            bias[[ix[a] for a in keep]] = math.log(len(eligible)/len(keep))
        if compact:
            index = torch.tensor(order, dtype=torch.long, device=dev)
            out[owner] = Page(p.k.index_select(2, index), p.v.index_select(2, index),
                              p.positions.index_select(0, index), bias.index_select(0, index))
        else:
            bias[[ix[a] for a in eligible - keep]] = -torch.inf
            out[owner] = Page(p.k, p.v, p.positions, bias)
    return Cache(cache.length, out, cache.mode, cache.batch)


def _append(old, k, v, positions):
    bias = torch.zeros(positions.numel(), device=k.device, dtype=torch.float32)
    if old is None:
        return Page(k, v, positions, bias)
    return Page(torch.cat((old.k, k), 2), torch.cat((old.v, v), 2),
                torch.cat((old.positions, positions)), torch.cat((old.bias, bias)))


class W10:
    def __init__(self, weights, shape=Shape()):
        self.shape = shape
        specs = shape.shapes()
        _require(set(weights) == set(specs), "Weight names do not match W10")
        self.device = weights["model.embed_tokens.weight"].device
        self.dtype = weights["model.embed_tokens.weight"].dtype
        for name, size in specs.items():
            t = weights[name]
            _require(tuple(t.shape) == size and t.device == self.device and t.dtype == self.dtype,
                     f"Tensor mismatch: {name}")
        self.w = weights
        self.layer = []
        for i in range(N_LAYERS):
            prefix = f"model.layers.{i}."
            self.layer.append({k[len(prefix):-len(".weight")]: v for k, v in weights.items() if k.startswith(prefix)})
        exp = torch.arange(0, shape.dim, 2, dtype=torch.float32, device=self.device) / shape.dim
        inv = 1.0 / (shape.theta ** exp)
        angles = torch.outer(torch.arange(shape.limit, device=self.device, dtype=torch.float32), inv)
        phases = torch.cat([angles, angles], -1)
        self.cos = phases.cos().to(self.dtype)
        self.sin = phases.sin().to(self.dtype)

    def _norm(self, x, weight):
        v = x.float()
        y = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + self.shape.eps)
        return y.to(x.dtype) * weight

    def _rope(self, t, positions):
        a, b = t.chunk(2, dim=-1)
        cos, sin = self.cos.index_select(0, positions), self.sin.index_select(0, positions)
        return t * cos + torch.cat((-b, a), -1) * sin

    def _attention(self, q, page, positions, shifted):
        # At t the author FA2 path uses only past rows. A single-token upward read
        # prepends one zero then strips the last column: [zero, rows 0 .. t-2].
        if page is None or page.k.shape[2] == 0:
            return torch.zeros_like(q)
        b, hq, t, d = q.shape
        hk = page.k.size(1)
        logits = q.float().reshape(b, hk, (hq // hk) * t, d) @ page.k.float().transpose(-2, -1)
        logits = logits.reshape(b, hq, t, -1) * (d ** -0.5)
        logits = logits + page.bias
        legal = page.positions[None, :] < (positions[:, None] - int(shifted))
        logits.masked_fill_(~legal[None, None], -torch.inf)
        # A zero K/V contributes one unit to Z, and no value to the numerator.
        if shifted:
            # Put the dummy column last so slicing it away below retains real V alignment.
            logits = torch.cat((logits, torch.zeros_like(logits[..., :1])), -1)
        # A fully masked first row must have zero attention output (no future leakage).
        empty = torch.isneginf(logits).all(-1, keepdim=True)
        prob = logits.masked_fill(empty, 0.).softmax(-1).masked_fill(empty, 0.)
        prob = prob[..., :page.k.size(2)].reshape(b, hk, (hq // hk) * t, -1)
        y = prob @ page.v.float()
        return y.view(b, hq, t, d).to(q.dtype)

    def _block(self, i, x, pos, pages, shifted):
        w = self.layer[i]
        normed = self._norm(x, w["input_layernorm"])
        b, t, _ = normed.shape
        def project(field):
            v = F.linear(normed, w["self_attn." + field + "_proj"])
            return v.view(b, t, -1, self.shape.dim).transpose(1, 2)
        q = self._rope(project("q"), pos)
        owner = SOURCE[i]
        if owner == i:
            pages[i] = _append(pages.get(i), self._rope(project("k"), pos), project("v"), pos)
        y = self._attention(q, pages.get(owner), pos, shifted and owner > i)
        y = y.transpose(1, 2).reshape(b, t, -1)
        x = x + F.linear(y, w["self_attn.o_proj"])
        p = self._norm(x, w["post_attention_layernorm"])
        h = F.silu(F.linear(p, w["mlp.gate_proj"])) * F.linear(p, w["mlp.up_proj"])
        return x + F.linear(h, w["mlp.down_proj"])

    def _lm(self, x):
        x = self._norm(x, self.w["model.norm.weight"])
        return F.linear(x, self.w["lm_head.weight"]).float()

    def _prepare(self, ids, cache, mode):
        ids = torch.as_tensor(ids, device=self.device)
        _require(ids.dtype in (torch.int32, torch.int64), "Token IDs must be integer tensors")
        _require(ids.ndim == 2 and min(ids.shape) > 0, "Need an unpadded [batch, time] tensor")
        _require(mode in ("paper", "released"), "Unknown mode")
        if cache is None:
            cache = Cache(0, {}, mode, ids.size(0))
        _require(cache.batch == ids.size(0) and cache.mode == mode, "Batch or mode mismatch")
        _require(cache.length + ids.size(1) <= self.shape.limit, "Context exceeds configured limit")
        pos = torch.arange(cache.length, cache.length + ids.size(1), device=self.device)
        return F.embedding(ids, self.w["model.embed_tokens.weight"]), pos, dict(cache.pages), cache

    @torch.inference_mode()
    def step(self, token_ids, cache=None, *, mode=None):
        """One token per batch item. Output logits [B,V] and a new cache."""
        ids = torch.as_tensor(token_ids, device=self.device)
        if ids.ndim == 0:
            ids = ids[None]
        if ids.ndim == 1:
            ids = ids[:, None]
        _require(ids.ndim == 2 and ids.size(1) == 1, "step() consumes one token per batch item")
        mode = mode or (cache.mode if cache is not None else "released")
        x, pos, pages, previous = self._prepare(ids, cache, mode)
        for i in range(N_LAYERS):
            x = self._block(i, x, pos, pages, mode == "released")
        return self._lm(x)[:, 0], Cache(previous.length+1, pages, mode, previous.batch)

    @torch.inference_mode()
    def prefill(self, token_ids, cache=None, *, method="sequential", last_only=False):
        """Unpadded [B,T] or [T] -> [B,T,V] (or [B,1,V] if last_only), Cache.

        sequential: force released q_len=1 semantics for the whole prompt.
        blocked: mathematically equivalent to sequential; parallel outer layers, pairs inside.
        native: default published long-input nine-pass schedule (>9), else sequential.
        paper / paper_blocked: strict-past control, including previous token on upward reads.
        """
        _require(method in METHODS, "Unknown prefill method")
        ids = torch.as_tensor(token_ids, device=self.device)
        if ids.ndim == 1:
            ids = ids[None]
        _require(ids.ndim == 2 and min(ids.shape) > 0, "Need [B,T] or [T]")
        mode = "paper" if method.startswith("paper") else "released"
        if method in ("sequential", "paper") or (method == "native" and ids.size(1) <= PASSES):
            # Deliberately independent reference, not a call to the blocked algorithm.
            logits = []
            for j in range(ids.size(1)):
                z, cache = self.step(ids[:, j], cache, mode=mode)
                if not last_only or j == ids.size(1)-1:
                    logits.append(z)
            return torch.stack(logits, 1), cache

        x, pos, pages, prev = self._prepare(ids, cache, mode)
        for i in range(5):
            x = self._block(i, x, pos, pages, False)
        b, t, _ = x.shape
        if method == "native":
            x = self._iterate(x, pos, pages, PASSES)
        else:
            chunks = []
            stride = 2 if mode == "released" else 1
            for start in range(0, t, stride):
                u = x[:, start:start+stride]
                cp = pos[start:start+stride]
                for i in range(5,17):
                    u = self._block(i, u, cp, pages, mode == "released")
                chunks.append(u)
            x = torch.cat(chunks, dim=1)
        for i in range(17, N_LAYERS):
            x = self._block(i, x, pos, pages, False)
        return self._lm(x[:, -1:] if last_only else x), Cache(prev.length+t, pages, mode, b)

    def _iterate(self, x, pos, pages, rounds):
        """Published long prefill: 5..16 are re-evaluated from the same layer-4 output."""
        old = pages.get(16)
        zero = x.new_zeros(x.size(0), self.shape.kv_heads, x.size(1), self.shape.dim)
        pages[16] = _append(old, zero, zero, pos)
        for _ in range(rounds):
            u = x
            for i in range(5,16):
                u = self._block(i, u, pos, pages, False)
            pages[16] = old
            u = self._block(16, u, pos, pages, False)
        return u


def validate_config(cfg):
    shape = Shape()
    required = {
        "model_type": "lckv-llama", "vocab_size": shape.vocab, "hidden_size": shape.width,
        "intermediate_size": shape.ff, "num_attention_heads": shape.heads,
        "num_key_value_heads": shape.kv_heads, "head_dim": shape.dim,
        "num_hidden_layers": N_LAYERS, "rms_norm_eps": shape.eps, "rope_theta": shape.theta,
        "max_position_embeddings": shape.limit, "hidden_act": "silu", "attention_bias": False,
        "mlp_bias": False, "force_nodiag": True, "use_sequential": False,
        "tie_word_embeddings": False, "rope_scaling": None, "pretraining_tp": 1,
        "forward_passes": 7, "backward_passes": 2, "layer_types": "_".join(map(str, SOURCE)),
    }
    for key, value in required.items():
        _require(key in cfg and cfg[key] == value, f"Wrong W10 configuration: {key}")
    return shape


def _read_weights(path, shape, device, dtype):
    from safetensors import safe_open
    expected = shape.shapes()
    weights = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        _require(set(f.keys()) == set(expected), "Wrong safetensors keys")
        for name, dims in expected.items():
            meta = f.get_slice(name)
            _require(tuple(meta.get_shape()) == dims and meta.get_dtype() == "BF16", f"Bad tensor: {name}")
        for name in expected:
            weights[name] = f.get_tensor(name).to(device=device, dtype=dtype)
    return weights


def load_model(path, device="cuda", dtype=torch.bfloat16):
    """Read only a local config.json and model.safetensors. No model-provided code runs."""
    root = Path(path)
    shape = validate_config(json.loads((root/"config.json").read_bytes()))
    return W10(_read_weights(root/"model.safetensors", shape, device, dtype), shape)


def difference(reference, test):
    _require(reference.shape == test.shape, "Logit shapes differ")
    _require(bool(torch.isfinite(reference).all() & torch.isfinite(test).all()), "Nonfinite logits")
    lp = reference.double().log_softmax(-1)
    lq = test.double().log_softmax(-1)
    kl = (lp.exp() * (lp-lq)).sum(-1)
    return dict(absmax=float((reference-test).abs().max()), kl_max=float(kl.max()),
                kl_last=float(kl[:, -1].mean()), agree=int((reference.argmax(-1) == test.argmax(-1)).sum()),
                count=kl.numel())


def _ids(path):
    if path.suffix == ".npy":
        import numpy as np
        ids = torch.from_numpy(np.load(path, allow_pickle=False))
    else:
        obj = json.loads(path.read_bytes())
        ids = torch.as_tensor(obj["input_ids"] if isinstance(obj, dict) else obj)
    if ids.ndim == 1:
        ids = ids[None]
    _require(ids.dtype in (torch.int32, torch.int64) and ids.ndim == 2, "Need integer [B,T] or [T]")
    _require(int(ids.min()) >= 0 and int(ids.max()) < Shape().vocab, "Invalid W10 token ID")
    return ids


@torch.inference_mode()
def check_tokens(net, ids, prefix):
    """Compare on fixed teacher tokens. Scores after processing a token predict the next one."""
    ids = ids.to(net.device)
    count = ids.size(1)
    _require(4 <= prefix < count <= net.shape.limit, "Need 4 <= prefix < total <= 2048")
    prefix_ids, suffix = ids[:, :prefix], ids[:, prefix:]
    baseline, state = net.prefill(prefix_ids, method="sequential")
    fast, fb = net.prefill(prefix_ids, method="blocked")
    native, nf = net.prefill(prefix_ids, method="native")
    paper, pc = net.prefill(prefix_ids, method="paper_blocked")
    result = dict(prefix=prefix, suffix=suffix.size(1), batch=ids.size(0),
                  sequential_vs_blocked=difference(baseline, fast),
                  sequential_vs_native=difference(baseline, native),
                  paper_vs_native=difference(paper, native),
                  sequential_vs_paper=difference(baseline, paper),
                  full_prefix_kv_bytes=state.kv_bytes)
    result["max_blocked_cache_error"] = max(
        float((getattr(state.pages[i], key)-getattr(fb.pages[i], key)).abs().max())
        for i in OWNERS for key in ("k","v"))
    ref, _ = net.prefill(suffix, state)
    stepped, _ = net.prefill(suffix, nf)
    result["suffix_after_native_vs_sequential"] = difference(ref, stepped)
    joint, _ = net.prefill(ids, method="blocked")
    result["split_vs_whole_blocked"] = difference(ref, joint[:, prefix:])
    # A compact lookup, without score compensation. Protect the first and final tokens.
    region = list(range(1, prefix-1))
    keep = region[::2]
    result["interventions"] = {}
    for i in (16, 21):
        compact = restrict(state, region, {i: keep})
        masked = restrict(state, region, {i: keep}, compact=False)
        z, c = net.prefill(suffix, compact, method="blocked")
        y, _ = net.prefill(suffix, masked, method="sequential")
        assert c.length == count
        result["interventions"][i] = dict(kv_bytes=compact.kv_bytes, aux_bytes=compact.aux_bytes,
            compact_vs_masked=difference(y, z), dense_vs_compact=difference(ref, z))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--ids", type=Path, help="JSON integer array, {input_ids: [...]} or .npy")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--prefix", type=int, help="Split before this absolute token position")
    ap.add_argument("--limit", type=int, default=32, help="First tokens to check, 0 uses all")
    args = ap.parse_args()
    if args.self_test:
        from test_lckv_ref import self_test
        self_test()
        return
    if args.model is None or args.ids is None:
        ap.error("Pass --self-test or --model DIR --ids FILE")
    ids = _ids(args.ids)
    _require(args.limit >= 0, "Negative limit")
    if args.limit:
        ids = ids[:, :args.limit]
    prefix = args.prefix if args.prefix is not None else max(4, ids.size(1) * 3 // 4)
    net = load_model(args.model, args.device, getattr(torch, args.dtype))
    out = check_tokens(net, ids, prefix)
    out.update(torch=torch.__version__, dtype=str(net.dtype), device=str(net.device), expected_revision=REVISION,
               config_sha=hashlib.sha256((args.model/"config.json").read_bytes()).hexdigest())
    print(json.dumps(out, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
