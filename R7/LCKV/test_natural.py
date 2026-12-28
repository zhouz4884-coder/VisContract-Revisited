"""Local synthetic verification of paired natural-LM evaluation, no model downloads."""
import json
import torch
import natural as n
import test_lckv_ref as t
import lckv_ref as ref


@torch.inference_mode()
def run():
    if not __debug__:
        raise RuntimeError("Do not run tests with -O")
    torch.set_num_threads(1)
    assert n.sha(ref.__file__) == n.SHA_REF
    raw = n.Path(n.__file__).with_name("wiki96.ids.json")
    assert n.sha(raw) == n.SHA_IDS
    inp = json.loads(raw.read_bytes())
    assert len(inp["input_ids"]) == 96 and len(set(inp["article"])) == 60
    assert len({tuple(z[:128]) for z in inp["input_ids"] if len(z)==145}) == 96
    assert all(len(n.support(i)[1]) == 8 for i in range(96))
    # Each actual memory shape is scored by a separate step-by-step forward. No test-side
    # use of the mask driver's selection code or its log-softmax reduction.
    max_nll = 0.
    for dtype,comp in [(torch.float32, False), (torch.bfloat16, True)]:
        model, ids = t.toy(dtype)
        values, checks = n.evaluate_batch(model,ids,[0,1],[3,4],prefix=11,check=True,compensate=comp)
        assert len(checks)==4
        for detail in checks.values():
            for arm, c in detail.items():
                assert c["compact_vs_masked"]["absmax"] < 2e-5
                assert c["masked_vs_batch"]["absmax"] < 2e-5
        state = model.prefill(ids[:1,:11], method="native")[1]
        region, keep = n.support(0,11,0)
        for arm, sparse in n.schedule().items():
            if arm == "repeat":
                continue
            c = ref.restrict(state,region,{i:keep for i in sparse},compensate=comp)
            y = []
            for j in range(11,15):
                logits, c = model.step(ids[:1,j], c)
                y.append(float(torch.nn.functional.cross_entropy(logits,ids[:1,j+1])))
            delta = abs(sum(y)/len(y)-values[0]["results"]["native"][arm][0])
            assert delta < 2e-5, (arm,delta)
            max_nll=max(max_nll,delta)
        for mode in n.METHODS:
            summary = n.summarize(values,mode)
            assert len(summary["scores"]) == 24 and summary["articles"] == 2
            assert abs(summary["scores"]["full"][1]) < 1.e-6
    print("PASS 48 physical schedules vs batch. Maximum mean NLL gap",max_nll)


if __name__ == "__main__":
    run()
