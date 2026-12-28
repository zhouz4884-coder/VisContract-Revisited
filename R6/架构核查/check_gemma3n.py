"""Offline Transformers 4.57.6 CPU routing check. No checkpoint, image, or task data."""
import torch, transformers
from transformers.models.gemma3n.configuration_gemma3n import Gemma3nTextConfig
from transformers.models.gemma3n.modeling_gemma3n import Gemma3nTextModel

assert transformers.__version__ == "4.57.6"
torch.set_num_threads(1)
torch.manual_seed(2628)

def tiny(n):
    cfg=Gemma3nTextConfig(vocab_size=97, vocab_size_per_layer_input=97, hidden_size=32,
             hidden_size_per_layer_input=8, intermediate_size=64, num_hidden_layers=n,
             num_attention_heads=8, num_key_value_heads=2, head_dim=4, laurel_rank=4,
             num_kv_shared_layers=n-20, sliding_window=512, attn_implementation="sdpa")
    return Gemma3nTextModel(cfg).eval()


def expected_owner(i):
    return i if i < 20 else (19 if (i + 1) % 5 == 0 else 18)


@torch.inference_mode()
def case(net, targets=(), explicit=True, cache=True):
    # One unpadded sequence. Positions [6, 262) only stand in for visual tokens.
    n = len(net.layers)
    s, e, length = 6, 262, 273
    ids = 1 + torch.arange(length).view(1, length) % 95
    handles, calls, kv, masks = [], [], [], []
    attn_out = {}

    def pre(module, args, kw):
        i = module.layer_idx
        calls.append(i)
        q = kw["cache_position"]
        mask = kw["attention_mask"]
        masks.append("none" if mask is None else str(mask.dtype))
        if not explicit:
            return
        assert len(q) == kw["hidden_states"].shape[1] and q[-1] < 511
        k = torch.arange(int(q[-1]) + 1, device=q.device)
        valid = (k[None, :] <= q[:, None])[None, None]
        if mask is not None:
            assert mask.dtype == torch.bool and torch.equal(mask, valid)
        if i in targets:
            # No mass correction. Only text queries after the pseudo-image are changed.
            drop = (k >= s) & (k < e) & (((k - s) % 16) != 8)
            valid = valid & ~((q[:, None] >= e) & drop[None, :])[None, None]
        kw["attention_mask"] = valid
        return args, kw

    def record(i):
        def get(module, args, out):
            attn_out[i, len(calls) > n] = out[0].clone()
        return get

    try:
        for i, layer in enumerate(net.layers):
            a = layer.self_attn
            source = a.kv_shared_layer_index if a.is_kv_shared_layer else i
            assert source == expected_owner(i)
            handles.append(a.register_forward_pre_hook(pre, with_kwargs=True))
            handles.append(a.register_forward_hook(record(i)))
            handles.append(a.k_proj.register_forward_hook(lambda mod, args, out, j=i: kv.append(j)))
        z = net(input_ids=ids, use_cache=cache, return_dict=True)
        assert calls == list(range(n)) and torch.isfinite(z.last_hidden_state).all()
        if not cache:
            assert kv == list(range(n))
            return z.last_hidden_state
        assert kv == list(range(20))
        state = z.past_key_values
        assert len(state.layers) == 20 and set(state.shared_layers) == {18, 19}
        for i in (18, 19):
            assert all(x.data_ptr() == y.data_ptr() for x, y in zip(state[i], state.shared_layers[i]))
        before = [(x.clone(), y.clone()) for x, y in state]
        z2 = net(input_ids=ids[:, :1], use_cache=True, return_dict=True, past_key_values=state)
        assert calls == list(range(n)) * 2 and kv == list(range(20)) * 2
        assert torch.isfinite(z2.last_hidden_state).all()
        return z.last_hidden_state, z2.last_hidden_state, before, attn_out, set(masks)
    finally:
        for handle in handles:
            handle.remove()


def run(n):
    net = tiny(n)
    native = case(net, explicit=False)
    base = case(net)
    other = case(net, explicit=False, cache=False)
    diff = [float((x-y).abs().max()) for x,y in zip(native[:2], base[:2])]
    off = float((native[0] - other).abs().max())
    assert off > 0
    print("depth", n, "incoming masks", native[-1], "native vs explicit", diff,
          "native vs no-cache prefill", off)
    group = (4, 9, 14, 19, 24)
    for targets in [(19,), (24,), group, tuple(i-1 for i in group), tuple(i+1 for i in group)]:
        out = case(net, targets)
        for a, b in zip(base[2], out[2]):
            for x, y in zip(a, b):
                assert torch.equal(x[:, :, :262], y[:, :, :262])
                if min(targets) >= 19:
                    assert torch.equal(x, y)
        for step in (False, True):
            first = next(i for i in range(n)
                         if not torch.equal(base[3][i, step], out[3][i, step]))
            assert first == min(targets)
        assert torch.equal(base[0][:, :262], out[0][:, :262])
        assert not torch.equal(base[0][:, 262:], out[0][:, 262:])
    print("PASS", n, "20 KV owners, unmodified image states, first changed reader on both calls")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    print(torch.__version__, transformers.__version__)
    for depth in (30, 35):
        run(depth)
