"""Synthetic-only, independent scalar replay. Run python -B rand13_test.py."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import rand13 as r


MODEL = "synthetic-r13"
MASK = (1 << 64)-1


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def scalar_key(counter):
    # Unsigned Python integers, separate from the vectorized signed Torch code.
    z = (counter+0x9E3779B97F4A7C15) & MASK
    z = ((z^(z >> 30))*0xBF58476D1CE4E5B9) & MASK
    z = ((z^(z >> 27))*0x94D049BB133111EB) & MASK
    return (z^(z >> 31)) ^ (1 << 63)


def scalar(x, y, a, head, row, end, seed, coords):
    """Enumerate and materialize each candidate, independently recomputing TV."""
    n = len(x)
    p = [str(v) for v in (MODEL, 7, 1, 4, 12)]
    msg = json.dumps(["rand13-v1", *p, end, seed], separators=(",", ":"))
    base = int.from_bytes(hashlib.sha256(msg.encode()).digest()[:8], "little")
    base += head*2**48 + row*2**22
    dist = lambda i,j: float(np.linalg.norm(coords[i]-coords[j]))
    tv = lambda u,v: float(.5*np.abs(u-v).sum())
    tv0 = tv(x, y)
    eligible = a*tv0 >= 1e-10
    count0 = np.count_nonzero(x != y)
    sx = np.argsort(-x, kind="stable")
    sy = np.argsort(-y, kind="stable")
    span0 = sum(x[i]*dist(i,j) for i,j in zip(sx, sy))
    full = sum(abs(x[i]-x[j]) for i in range(n) for j in range(i))/(n-1)
    best = None
    winner = y.copy() if eligible else x.copy()
    cand_tv = sep = new_count = new_span = 0.
    for stream in range(16):
        indices = sorted(range(n), key=lambda i: scalar_key(base+stream*(1<<16)+i))
        lo, hi = 2, n
        k = min(n, max(2, round(n*tv0/max(full, 1e-30))))
        for trial in range(4):
            cycle = indices[:k]
            sources = cycle[1:] + cycle[:1]
            z = x.copy()
            z[cycle] = x[sources]
            q = tv(x,z)
            away = tv(y,z)
            if eligible and 9*tv0 <= 10*q <= 11*tv0 and 10*away >= tv0:
                count = np.count_nonzero(x != z)
                span = sum(x[i]*dist(i,j) for i,j in zip(sources, cycle))
                key = (round(abs(q/tv0-1)*1e12), abs(count-count0),
                       round(abs(span-span0)*1e12), stream, trial)
                if best is None or key < best:
                    best, winner = key, z
                    cand_tv, sep, new_count, new_span = q, away, count, span
            if q < tv0:
                lo = min(k+1,hi)
            else:
                hi = max(k-1,lo)
            k = min((lo+hi)//2, 2*k)
    ok = best is not None
    failed = eligible and not ok
    mass = tv0*a
    w = mass if ok else 0.
    expected = dict(
        target_mass=mass*eligible, matched_mass=w, failed_mass=mass*failed,
        tiny_mass=mass*(not eligible), points=1, eligible=int(eligible),
        matched=int(ok), failed=int(failed), tiny=int(not eligible),
        candidate_mass=a*cand_tv, separation_mass=a*sep,
        tv_rel_gap_mass=a*abs(cand_tv-tv0) if ok else 0.,
        count_gap_mass=w*abs(count0-new_count), span_gap_mass=w*abs(span0-new_span),
        target_count_mass=w*count0, candidate_count_mass=w*new_count,
        target_span_mass=w*span0, candidate_span_mass=w*new_span,
        coords2d_points=int(coords.shape[-1] == 2),
    )
    return winner, np.array([expected[k] for k in r.FIELDS])


def run_scalar_cases(device):
    random = np.random.default_rng(13013)
    npoints = 0
    stats = np.zeros(len(r.FIELDS))
    max_diff = 0.
    digest = hashlib.sha256()
    for n in (3, 5, 9, 17):
        # Exact binary fractions including ties, zeros and no-motion rows.
        x = random.multinomial(64, np.ones(n)/n, size=(3, 6))/64.
        y = random.permuted(x, axis=-1)
        y[0,0] = x[0,0]
        a = random.integers(1, 65, size=(3,6,1))/64.
        a[1,1] = 0.
        for end in ("L","H"):
            if end == "L":
                coords = np.linspace(0., 1., n)[:, None]
                coords_arg = None
            else:
                coords = np.stack([np.arange(n) % 5, np.arange(n)//5], axis=1)/4.
                coords_arg = coords
            for seed, dtype in zip(r.SEEDS, [torch.float64, torch.float32, torch.bfloat16]):
                inputs = [torch.tensor(z, device=device, dtype=dtype) for z in (x,y,a)]
                copies = [u.clone() for u in inputs]
                out, actual = r.match(*inputs, MODEL, 7, 1, 4, 12, end, seed, coords_arg)
                check(out.dtype == dtype and out.device == inputs[0].device, "result dtype/device")
                check(actual.device == out.device and actual.dtype == torch.float64, "stat dtype/device")
                check(all(torch.equal(u,v) for u,v in zip(inputs,copies)), "input mutated")
                expected = np.zeros(len(r.FIELDS))
                ref = np.empty_like(x)
                for head in range(3):
                    for query in range(6):
                        prob, row = scalar(x[head,query], y[head,query], a[head,query,0],
                                           head, query, end, seed, coords)
                        ref[head, query] = prob
                        expected += row
                        npoints += 1
                arr = out.double().cpu().numpy()
                np.testing.assert_array_equal(arr,ref)
                delta = np.abs(actual.cpu().numpy()-expected).max()
                check(delta < 2e-11, (n, end, seed, delta))
                max_diff = max(max_diff, float(delta))
                stats += expected
                digest.update(arr.astype("<f8").tobytes())
    return dict(points=npoints, max_stat_sum_error=max_diff, output_sha256=digest.hexdigest(),
                totals=dict(zip(r.FIELDS, stats.tolist())))


def edge_cases(device):
    # Two positions admit only identity or dest. Unmatched uses dest, not x.
    x = torch.tensor([.75,.25], device=device, dtype=torch.float64).expand(1,4,2)
    y = x.flip(-1)
    a = torch.tensor([1., 2e-10, 1e-10, 0.],device=device,dtype=x.dtype).view(1,4,1)
    p, acc = r.match(x,y,a,MODEL,7,1,4,12,"L",1301)
    check(torch.equal(p[:,:2], y[:,:2]) and torch.equal(p[:,2:], x[:,2:]),
          "fail/tiny or inclusive 1e-10 threshold")
    s = dict(zip(r.FIELDS, acc.tolist()))
    check(s["failed"] == 2 and s["tiny"] == 2 and s["matched_mass"] == 0.,
          "two-position diagnostics")
    check(abs(s["target_mass"]-(.5+1e-10)) < 1e-15, "excluded tiny mass")
    for n in (0, 1, 8):
        v = torch.full((2, 3, n), 1/max(n,1), device=device)
        z, t = r.match(v,v,torch.ones((2,3,1), device=device),MODEL,2,1,0,12,"H",1303)
        check(torch.equal(v,z) and t[0].item() == 0 and t[r.FIELDS.index("tiny")].item() == 6,
              "empty/constant input")
    keys = [MODEL,7,1,4,12,"L",1301]
    variants = [[*keys[:i],a,*keys[i+1:]]
                for i,a in enumerate(("other",8,2,5,13,"H",1303))]
    check(len({r._context(*k) for k in [keys]+variants}) == 8, "context collisions")
    return dict(two_position_stats=s, zero_mass_sizes=[0,1,8], context_checks=8)


def large_case(device):
    # Noncontiguous inputs, shard offsets, and alternate internal chunk limits.
    g = torch.Generator().manual_seed(13013)
    logits = torch.randn((3001,2,192), generator=g)
    order = (logits+.45*torch.randn(logits.shape, generator=g)).argsort(-1)
    p = logits.softmax(-1)
    dest = torch.empty_like(p).scatter_(-1, order, p.sort(-1).values)
    a = torch.rand((3001,2,1), generator=g)
    x, y, alpha = [u.transpose(0,1).to(device) for u in (p,dest,a)]
    out, stats = r.match(x,y,alpha,MODEL,7,1,4,12,"H",1302)
    mark = r._WORKING_ELEMENTS
    try:
        r._WORKING_ELEMENTS = mark//3
        parts = [r.match(x[:,i:k],y[:,i:k],alpha[:,i:k],MODEL,7,1,(4,i),12,"H",1302)
                 for i,k in ((0,31), (31,1549), (1549,3001))]
    finally:
        r._WORKING_ELEMENTS = mark
    check(torch.equal(out, torch.cat([o for o,s in parts], dim=1)), "shards change draws")
    torch.testing.assert_close(stats, sum(s for o,s in parts), rtol=2e-12, atol=2e-10)
    check(torch.equal(out.sort(-1).values, x.sort(-1).values), "histogram mismatch")
    tv = lambda u,v: .5*(u.double()-v.double()).abs().sum(-1)
    tv0 = tv(x,y)
    mass = alpha[...,0].double()*tv0
    ok = (mass >= 1e-10) & (out != y).any(-1)
    ratio = tv(x,out)[ok]/tv0[ok]
    sep_ratio = tv(out,y)[ok]/tv0[ok]
    check(bool(((ratio >= .9) & (ratio <= 1.1) & (sep_ratio >= .1)).all()), "gate failure")
    torch.testing.assert_close(stats[0], mass[mass>=1e-10].sum())
    torch.testing.assert_close(stats[1], mass[ok].sum())
    return dict(shape=list(x.shape), shards_equal=True, histogram_equal=True,
                matched=int(ok.sum().item()), mass_coverage=float(stats[1]/stats[0]),
                min_tv_ratio=float(ratio.min()), max_tv_ratio=float(ratio.max()),
                min_separation_ratio=float(sep_ratio.min()))


def main():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rng = torch.get_rng_state().clone()
    results = {}
    for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        results[device] = dict(scalar=run_scalar_cases(device), cases=edge_cases(device),
                               large=large_case(device))
    check(torch.equal(rng,torch.get_rng_state()), "global CPU RNG changed")
    if "cuda" in results:
        check(results["cuda"]["scalar"]["output_sha256"] ==
              results["cpu"]["scalar"]["output_sha256"], "CPU/GPU scalar samples disagree")
    path = Path(__file__).with_name("rand13_test.json")
    result = dict(status="PASS", scope="synthetic controls only; no CAL or DEV data",
                  source_sha256=hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest(),
                  torch=str(torch.__version__), numpy=np.__version__,
                  cuda_tested="cuda" in results, global_cpu_rng_unchanged=True,
                  seeds=r.SEEDS, streams=r._STREAMS, trials_per_stream=r._TRIALS,
                  results=results)
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
