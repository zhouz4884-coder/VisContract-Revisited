"""Synthetic-only R13 solver checks. No data/model/old result reads.

    python -B opt13_test.py --device cpu --hull
    python -B opt13_test.py --device cuda --bench

--hull imports only the local synthetic protocol reference check_hull.py.
--bench reports device wall time on synthetic inputs, not model throughput.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path
import time

import torch

import opt13final as opt13

D = torch.float64
SEED = 13032026


def sq(a):
    return a.square().sum(-1)


def check(ok, detail):
    if not bool(ok):
        raise AssertionError(detail)


def make(B, N, d, variant=0, device='cpu', uniform=False):
    rng = torch.Generator(device=device).manual_seed(SEED + variant)
    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=D, device=device)
    rows = torch.arange(N, device=device)
    ix = torch.arange(B, device=device)
    lengths = torch.full_like(ix, N) if uniform else N - ix % max(1, N // 2)
    seen = rows[None] < lengths[:, None]
    V = rand(B, N, d)
    mu = rand(B, d) * .1
    t = rand(B, d)
    bare = ix % 3 == 0
    t[bare] = 0.
    logits = [rand(B, N).masked_fill(~seen, -math.inf) for _ in range(2)]
    p, q = [a.softmax(-1) for a in logits]
    low = p.sort(descending=True).values
    high = q.sort(descending=True).values
    a, b = rand(2, B).sigmoid().unbind()
    a[bare] = 1.
    b[bare] = 1.
    if not uniform:
        V[1::11] = mu[1::11, None]
        q[2::11] = high[2::11]
        V[3::11] = mu[3::11, None] + rand(len(V[3::11]), N, 1)
        q[4::11] = low[4::11]
        high[4::11] = low[4::11]
        b[4::11] = a[4::11]
        a[5::11] = torch.where(bare[5::11], 1., 0.)
        b[7::11] = torch.where(bare[7::11], 1., 0.)
        V[~seen] = 0.
    m = torch.bmm(low[:, None, :], V).squeeze(1)
    def apply(mass, weights):
        return (1. - mass[:, None]) * t + mass[:, None] * torch.bmm(weights[:, None], V).squeeze(1)
    y = apply(b, q)
    lll = apply(a, low)
    hhl = apply(b, high)
    if not uniform:
        V[~seen] = math.nan
    return (V, t, mu, m, y, lll, hhl), dict(no_text=bare, lengths=lengths), (low, q, a, b)


def run(dev, data, kw, **kwargs):
    args = tuple(v.to(dev) for v in data)
    flags = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in kw.items()}
    out = opt13.q_project(*args, **flags, **kwargs)
    return {k: v.cpu() for k, v in out.items()}


def basics(dev):
    z = torch.tensor
    V = z([[[0.], [0.], [1.]], [[1.], [1.], [1.]]], dtype=D)
    mu = V.mean(1)
    t = torch.zeros_like(mu)
    m = z([[.1], [1.]], dtype=D)
    y = z([[.22], [1.]], dtype=D)
    hhl = z([[.09], [1.]], dtype=D)
    args = (V, t, mu, m, y, m, hhl)
    start = run(dev, args, dict(no_text=True), steps=0)
    ans = run(dev, args, dict(no_text=True))
    check(abs(float(ans['ES'][0]) - 1 / 90000) < 1.e-15, ans)
    check(start['lower'][0] < .9 * start['ES'][0] < start['upper'][0], start)
    check(ans['steps'][0] > 0 and ans['upper'][0] < 1.e-24 and ans['converged'][0], ans)
    check(ans['degenerate'][1] and not ans['converged'][1], ans)
    # Each head alone has distance .8 to Q, but a downstream sum
    # can cancel the two opposing residuals exactly.
    V = z([[[-1.], [1.]], [[1.], [-1.]]], dtype=D, device=dev)
    mu = V.mean(1)
    m = .7 * V[:, 0]
    y = -.8 * V[:, 0]
    hhl = -y
    out = opt13.q_project(V, mu, mu, m, y, m, hhl)
    check((out['lower'] - .64).abs().max() < 1.e-10, out)
    check((out['upper'] - .64).abs().max() < 1.e-10, out)
    on = torch.ones(1, 2, dtype=D, device=dev)
    cancel = opt13.joint_bound(on, V, mu, mu, y, out['Q'])
    align = opt13.joint_bound(on * z([1., -1.], device=dev), V, mu, mu, y, out['Q'])
    check(cancel['lower'] == 0 and cancel['upper'] < 1.e-24, cancel)
    check(abs(float(align['lower']) - 2.56) < 1.e-10 and abs(float(align['upper']) - 2.56) < 1.e-10, align)
    # All leading axes are preserved and the mask can be per query.
    q = opt13.q_project(V[None], mu[None], mu[None], m[None], y[None], m[None], hhl[None],
                        no_text=torch.tensor([[False, True]], device=dev))
    check(q['Q'].shape == (1, 2, 1) and q['upper'].shape == (1, 2), q)
    check(float(q['a'][0, 1]) == 1., q)
    return dict(three_position_ES=ans['ES'][0].item(), three_position_Q_upper=ans['upper'][0].item(),
                two_single_lower=out['lower'].tolist(), joint_cancel_upper=cancel['upper'].item(),
                joint_align_lower=align['lower'].item())


def independent(dev, hull):
    result = []
    if hull:
        filename = Path(__file__).resolve().parents[1] / '协议预检' / 'check_hull.py'
        spec = importlib.util.spec_from_file_location('hull', filename)
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
    for k, (B, N, d) in enumerate([(33, 6, 1), (33, 8, 3), (33, 9, 7), (22, 23, 128),
                                   (11, 33, 256), (11, 65, 512)]):
        data, kw, extra = make(B, N, d, k)
        V, t, mu, m, y, lll, hhl = data
        mask = kw['no_text']
        ans = run(dev, data, kw, rtol=1.e-7)
        same = run(dev, data, kw, rtol=1.e-7, steps=0)
        check(all(v.isfinite().all() for v in ans.values()), ('nonfinite', k))
        err = ans['upper']
        gap = err - ans['lower']
        ES = ans['ES']
        scale = 1 + sq(y) + sq(lll)
        check((gap >= -1.e-11 * scale).all(), ('invalid bounds', k, gap))
        check((err <= same['upper'] + 1.e-11 * scale).all(), ('lost an anchor', k))
        check((ES <= sq(lll - y) + 1.e-11 * scale).all(), ('S nesting', k))
        check((ans['lower'] >= 0).all() and (ans['steps'] <= 256).all(), ('status', k))
        check(torch.equal(ans['converged'], (gap <= 1.e-7 * ES) & ~ans['degenerate']), ('tolerance', k))
        check(torch.equal(ans['degenerate'], ES <= 1.e-12 * torch.maximum(sq(y), sq(lll)).clamp_min(1.)), ('degenerate', k))
        a, b = ans['a'], ans['b']
        check(((a >= 0.) & (a <= 1.) & (b >= .5) & (b <= 2.)).all() and (a[mask] == 1.).all(), ('S domain', k))
        decoded = (1. - a[:, None]) * t + a[:, None] * (mu + b[:, None] * (m - mu))
        check((sq(decoded - ans['S']) <= 1.e-21 * scale).all(), ('S reconstruction', k))
        check(((sq(ans['Q'] - y) - err).abs() <= 1.e-11 * scale).all(), ('Q reconstruction', k))
        cpu = run('cpu', data, kw, backend='torch', rtol=1.e-7) if dev.type == 'cuda' else ans
        check(((cpu['ES'] - ES).abs() <= 1.e-11 * scale).all(), ('different S', k))
        ref_gap = cpu['upper'] - cpu['lower']
        check((ans['lower'] <= cpu['upper'] + 1.e-10 * scale).all(), ('Q lower', k))
        check((err >= cpu['lower'] - 1.e-10 * scale).all(), ('Q upper', k))
        check((sq(ans['Q'] - cpu['Q']) <= 2. * (gap + ref_gap) + 1.e-10 * scale).all(), ('Q points', k))
        valid = ~ans['degenerate']
        report = dict(B=B, N=N, D=d, max_steps=ans['steps'].max().item(),
                      degenerate=int((~valid).sum()), unresolved=int((valid & ~ans['converged']).sum()),
                      max_gap_over_ES=float((gap[valid] / ES[valid]).max()) if valid.any() else None,
                      max_delta_S=float((cpu['S'] - ans['S']).abs().max()),
                      max_delta_Q=float((cpu['Q'] - ans['Q']).abs().max()))
        if hull and d <= 7:
            low, pH, aL, aH = extra
            s_err, q_err = [], []
            for i in range(B):
                n = int(kw['lengths'][i])
                inp = V[i, :n], mu[i], None if mask[i] else t[i], low[i, :n], pH[i, :n], float(aL[i]), float(aH[i]), (.5, 2.)
                C, sv, y0, sw, hw, lw = ref.build(*inp)
                _, probe = ref.project_q(C, y0, sw, hw, lw, rtol=1.e-7)
                slsqp = ref.reference_qp(C, y0)
                check(float(ans['lower'][i]) - 1.e-8 <= slsqp <= float(err[i]) + 1.e-8,
                      ('SLSQP outside certificate', k, i))
                check(float(ans['lower'][i]) - 1.e-10 <= probe['upper'] and
                      probe['lower'] <= float(err[i]) + 1.e-10, ('CPU probe', k, i))
                s_err.append(abs(probe['ES'] - float(ES[i])))
                q_err.append(abs(slsqp - float(err[i])))
            check(max(s_err) < 1.e-10, ('S probe', k, max(s_err)))
            report.update(max_S_vs_ref=max(s_err), max_Q_upper_vs_slsqp=max(q_err))
        result.append(report)
    return result


def joint(dev):
    rng = torch.Generator().manual_seed(SEED)
    supports = []
    for i in range(8):
        data, kw, _ = make(3, 4, 5, i + 200)
        V, t, mu, m, y, lll, hhl = data
        W = torch.randn(7, 15, generator=rng, dtype=D)
        ans = run(dev, data, kw)
        for name in ('S', 'Q'):
            x = ans[name]
            out = opt13.joint_bound(*(v.to(dev) for v in (W, V, t, mu, y, x)),
                                    **{k: v.to(dev) for k, v in kw.items()})
            # Brute force the Cartesian product of extreme points.
            vertices = []
            for h in range(3):
                n = int(kw['lengths'][h])
                r = V[h, :n] - mu[h]
                c = r.cumsum(0) / torch.arange(1, n + 1, dtype=D)[:, None]
                v = torch.cat((mu[h] + .5 * c, mu[h] + 2. * c))
                if not kw['no_text'][h]:
                    v = torch.cat((v, t[h:h + 1]))
                vertices.append(v)
            grid = torch.stack([torch.cat(z) for z in itertools.product(*vertices)])
            z = W @ (x - y).flatten()
            dots = ((grid - y.flatten()) @ W.T) @ z
            diff = abs(float(dots.min()) - float(out['support']))
            check(diff < 1.e-9 * (1. + abs(float(dots.min()))), ('joint support', i, diff))
            check(0 <= float(out['lower']) <= float(out['upper']) + 1.e-10, ('joint bounds', i))
            supports.append(diff)
    return dict(cases=len(supports), max_abs_support_error=max(supports))


def skinny(dev):
    """Known interior targets, with triangle heights from 1e-16 to 1e-1."""
    rng = torch.Generator().manual_seed(SEED)
    errors = {}
    n = 2048
    for d in (1, 7, 128):
        t, mu, h, _ = torch.randn(4, n, d, generator=rng, dtype=D)
        thin = torch.pow(10., torch.linspace(-16., -1., n, dtype=D))[:, None]
        m = mu + .3 * (mu - t) + thin * h
        a, b = torch.rand(2, n, 1, generator=rng, dtype=D).unbind()
        y = (1. - a) * t + a * (mu + (.5 + 1.5 * b) * (m - mu))
        projected = opt13.s_project(*(x.to(dev) for x in (t, mu, m, y)))['S'].cpu()
        err = float(((projected - y).norm(dim=1) / (1. + y.norm(dim=1))).max())
        check(err < 1.e-9, ('nearly collinear triangle', d, err))
        errors[str(d)] = err
    return dict(cases=n * len(errors), max_normalized_delta=errors)


def bench(dev):
    if dev.type != 'cuda':
        raise ValueError("use --bench only on CUDA")
    reports = []
    for B, N, d in [(8, 256, 512), (12, 256, 256), (28, 2976, 128), (128, 2976, 128)]:
        data, kw, _ = make(B, N, d, device=dev, uniform=True)
        V, t, mu, m, y, lll, hhl = data
        out = opt13.q_project(*data, **kw)
        torch.cuda.synchronize(dev)
        start_mem = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        start = time.perf_counter()
        for _ in range(8):
            out = opt13.q_project(*data, **kw)
        torch.cuda.synchronize(dev)
        q_ms = (time.perf_counter() - start) * 1000 / 8
        peak = (torch.cuda.max_memory_allocated(dev) - start_mem) / 2 ** 20
        start = time.perf_counter()
        for _ in range(64):
            opt13.s_project(t, mu, m, y)
        torch.cuda.synchronize(dev)
        s_ms = (time.perf_counter() - start) * 1000 / 64
        valid = ~out['degenerate']
        reports.append(dict(B=B, N=N, D=d, Q_ms=q_ms, S_ms=s_ms, peak_increment_MiB=peak,
                         unresolved=int((valid & ~out['converged']).sum()), mean_steps=float(out['steps'].double().mean()),
                         max_steps=int(out['steps'].max())))
        del data, V, kw
    return reports


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cpu')
    p.add_argument('--hull', action='store_true')
    p.add_argument('--bench', action='store_true')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    dev = torch.device(args.device)
    torch.set_num_threads(1)
    report = dict(status='PASS', scope='synthetic only', seed=SEED, device=str(dev),
                  torch=str(torch.__version__), basics=basics(dev), checks=independent(dev, args.hull),
                  joint=joint(dev), skinny=skinny(dev), check_hull=bool(args.hull))
    if args.bench:
        report['synthetic_bench'] = bench(dev)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        if not args.out.name.startswith('opt13_test') or args.out.suffix != '.json':
            raise ValueError("use opt13_test*.json")
        with args.out.open('x', encoding='utf8') as f:
            f.write(encoded + '\n')
    print(encoded)


if __name__ == '__main__':
    main()
