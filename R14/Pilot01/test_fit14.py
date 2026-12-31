"""Deterministic synthetic checks, no model files or data.

From Pilot01 run python -B test_fit14.py. When a CUDA runtime is available,
pass --cuda for an additional same-input FP64 comparison to CPU.
"""
import itertools
import json
import os
import sys
import time
import unittest

# Some Windows Anaconda stacks load incompatible OpenMP runtimes for
# NumPy and torch. Use the sequential MKL backend only in this test process.
if __name__ == "__main__" and sys.platform == "win32":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import numpy as np
import torch

import fit14

F = torch.float64
CHECK_CUDA = "--cuda" in sys.argv
STATS = {}


def t64(a):
    return torch.as_tensor(a, dtype=F)


def close(a, b, atol=1.e-9):
    a, b = np.asarray(a), np.asarray(b)
    np.testing.assert_allclose(a, b, atol=atol, rtol=atol)


def softmax(z):
    v = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return v / v.sum(-1, keepdims=True)


def profile_reference(base, p, k, v):
    """Minimize on one axis at a time using the profiled convex objective.

    Independent NumPy calculation, no Newton step, Hessian or line search.
    All inputs here have dense, valid rows.
    """
    def grad(x, y, g):
        q = softmax(base + x * k + y * v)
        coef = x if g is k else y
        return ((q - p) * g).sum(-1).mean() + .01 * coef

    def solve_y(x):
        lo, hi = -1., 1.
        for _ in range(48):
            mid = (hi + lo) / 2.
            if grad(x, mid, v) > 0:
                hi = mid
            else:
                lo = mid
        return (hi + lo) / 2.

    lo, hi = -1., 1.
    for _ in range(48):
        mid = (hi + lo) / 2.
        if grad(mid, solve_y(mid), k) > 0:
            hi = mid
        else:
            lo = mid
    x = (hi + lo) / 2.
    return np.array([x, solve_y(x)])


def box_reference(U, a, b):
    """Exhaust all faces in original observation space. Used only for H<=4."""
    trials = []
    for pattern in itertools.product((-1., 0., 1.), repeat=U.shape[1]):
        x = np.asarray(pattern)
        free = x < 0
        if free.any():
            x[free] = b
            x[free] += np.linalg.lstsq(U[:, free], a - U @ x, rcond=None)[0]
        if np.min(x) < -1.e-10 or np.max(x) > 1. + 1.e-10:
            continue
        x = np.clip(x, 0., 1.)
        grad = U.T @ (U @ x - a)
        if np.max(np.abs(x - np.clip(x - grad, 0., 1.))) < 1.e-9:
            trials.append(x)
    if not trials:
        raise AssertionError("no feasible minimum in independent check")
    return min(trials, key=lambda x: np.sum((x - b) ** 2))


def energy_reference(C, D, E, scales):
    """Per-view and per-layer scalar loops independent of the batched code."""
    L, n, views = E.shape
    b = np.zeros(L)
    bar = np.zeros((L, views))
    center = np.zeros_like(bar)
    slope = np.zeros(views)
    for v in range(views):
        num, den, weight = 0., 0., 0.
        for l in range(L):
            dsum = sum(D[l])
            if dsum > 0.:
                b[l] = np.clip(sum(C[l]) / (2 * dsum), 0., 1.)
            bar[l, v] = sum(E[l, :, v]) / n
            x = (np.log1p(E[l, :, v] / bar[l, v]) if bar[l, v] > 0. else np.zeros(n))
            if dsum > 0.:
                center[l, v] = np.dot(x, D[l]) / dsum
            for i in range(n):
                r = x[i] - center[l, v]
                num += r * (C[l, i] - 2 * D[l, i] * b[l]) / scales[l]
                den += 2 * D[l, i] * r * r / scales[l]
                weight += D[l, i] / scales[l]
        if den > 1.e-14 * weight:
            slope[v] = num / den
    return dict(b=b, bar=bar, center=center, slope=slope)


class FitTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1401)

    def test_beta_endpoints_mask_alignment(self):
        z = t64(self.rng.normal(size=(11, 7, 29)))
        z[:, -3] = 4.
        z[:, -2, 1:] = -torch.inf
        z[:, -1] = -torch.inf
        z[:5, 2, 2:8] = -torch.inf
        target = t64([.2, .87, 1.31, 3., 1., 1., 1.])
        p = torch.softmax(z * target[None, :, None], dim=-1)
        p[:, -1] = 0.
        b = fit14.beta(z, p)
        close(b, target.clamp(.5, 2.), 1.e-12)
        index = self.rng.permutation(29)
        close(fit14.beta(z[..., index], p[..., index]), b, 1.e-12)
        z = t64([[[4., -1., 0., -2.]]])
        p = torch.softmax(-z, -1)
        self.assertEqual(float(fit14.beta(z, p)), .5)
        self.assertAlmostEqual(float(fit14.beta(z, torch.softmax(z, -1))), 1.)
        z = z[..., :0]
        close(fit14.beta(z, z), 1.)
        theta, diag = fit14.addr(z, z, t64([1.]), z, z[None])
        close(theta, 0.)
        self.assertEqual(diag["projected_grad_inf"], 0.)

    def test_addr_profile_and_padding(self):
        z = self.rng.normal(size=(11, 3, 13))
        gk = self.rng.normal(size=z.shape)
        vs = self.rng.normal(size=(5, *z.shape))
        vs[0] = 0.
        vs[1] = gk
        p = softmax(1.28*z + 1.9*gk - 1.7*vs[2])
        beta = fit14.beta(t64(z), t64(p))
        base = z * np.asarray(beta)[None, :, None]
        th, info = fit14.addr(t64(z), t64(p), beta, t64(gk), t64(vs))
        expected = np.array([profile_reference(base, p, gk, v) for v in vs])
        STATS["addr_profile_max_abs"] = float(np.max(np.abs(np.asarray(th) - expected)))
        close(th, expected)
        self.assertEqual(float(th[0, 1]), 0.)
        self.assertLess(info["projected_grad_inf"], 1.e-7)
        self.assertTrue(np.any(np.abs(expected) > .999999))
        pad = torch.nn.functional.pad
        z1, p1 = pad(t64(z), (0, 7), value=-torch.inf), pad(t64(p), (0, 7))
        th1, _ = fit14.addr(z1, p1, beta, pad(t64(gk), (0, 7)), pad(t64(vs), (0, 7)))
        close(th1, expected)
        # An empty head in a page is excluded and contributes no count.
        z1[0, 0, :] = -torch.inf
        p1[0, 0, :] = 0.
        th2, _ = fit14.addr(z1, p1, beta, pad(t64(gk), (0, 7)), pad(t64(vs), (0, 7)))
        logits = base.reshape(-1, 13)[1:]
        q = p.reshape(-1, 13)[1:]
        check = profile_reference(logits, q, gk.reshape(-1, 13)[1:], vs[4].reshape(-1, 13)[1:])
        close(th2[4], check)

    def test_addr_projected_gradient_random(self):
        worst = 0.
        for i in range(64):
            rng = self.rng
            scale = (.1, 1., 10., 40.)[i % 4]
            z = t64(rng.normal(size=(3, 6, 7)) * scale)
            v = t64(rng.normal(size=(8, *z.shape)) * scale)
            v[0] = 0.
            v[1] = v[2]
            v[3] = -v[2]
            g = v[2].clone()
            p = torch.softmax(z + 2. * g + v[4], -1)
            b = fit14.beta(z, p)
            theta, info = fit14.addr(z, p, b, g, v)
            self.assertTrue(info["converged"])
            theta.requires_grad_(True)
            u = z * b[None, :, None] + theta[:, 0, None, None, None] * g
            u = u + theta[:, 1, None, None, None] * v
            ce = -(torch.log_softmax(u, -1) * p).sum(-1).mean((1, 2))
            loss = ce.sum() + .005 * theta.square().sum()
            grad, = torch.autograd.grad(loss, theta)
            resid = (theta - (theta - grad).clamp(-1., 1.)).abs().max()
            worst = max(worst, float(resid.detach()))
        self.assertLess(worst, 1.e-7)
        STATS["addr_autograd_max_pg"] = worst

    def test_head_random_faces_and_nearest_tie(self):
        rng = self.rng
        worst, pg = 0., 0.
        for i in range(1000):
            h = 1 + (i % 4)
            n = 1 + (i // 4) % 6
            U = rng.normal(size=(n, h))
            if i % 5 == 0:
                U[:, -1] = U[:, 0]
            if i % 7 == 0:
                U[:, 0] = 0.
            if i % 11 == 0:
                U[:] = 0.
            a = rng.normal(size=n)
            b = rng.random()
            G = U.T @ U / n
            y = U.T @ a / n
            x, diag = fit14.head(t64(G), t64(y), b)
            pg = max(pg, diag["projected_grad_inf"])
            ref = box_reference(U, a, b)
            err = float(np.abs(np.asarray(x) - ref).max())
            if err > 1.e-9:
                self.fail(f"mismatch {i=} {x=} {ref=} {err=}")
            worst = max(worst, err)
        STATS.update(head_reference_max_abs=worst, head_max_pg=pg, head_cases=1000)
        self.assertLess(pg, 1.e-7)
        # x1 + x2 = .6, x3 is not identifiable. All three are coupled by
        # distance to the same layer step in the secondary minimization.
        U = t64([[1., 1., 0.]])
        x, diag = fit14.head(U.T @ U, U.T @ t64([.6]), .8)
        close(x, [.3, .3, .8])
        self.assertEqual(diag["rank"], 1)
        # Correct solution is not the vector of independent head optima.
        U = t64([[1., 1.], [1., 0.]])
        x, _ = fit14.head(U.T @ U, U.T @ t64([1., .2]), .7)
        close(x, [.2, .8])

    def test_energy_all_folds_and_degeneracy(self):
        rng = self.rng
        D = rng.uniform(0., 3., size=(12, 12))
        C = 2 * D * rng.normal(.5, .4, size=D.shape)
        E = rng.uniform(size=(*D.shape, 7))
        C[0] = D[0] = 0.
        E[..., 0] = D
        E[..., 1] = 0.
        E[..., 2] = 1.
        s = rng.uniform(.1, 2., size=D.shape[0])
        for j in range(12):
            use = np.arange(12) != j
            inputs = (C[:, use], D[:, use], E[:, use], s)
            params = fit14.energy(*map(t64, inputs))
            ref = energy_reference(*inputs)
            for k in ref:
                close(params[k], ref[k], 1.e-12)
            pred = fit14.energy_apply(params, t64(E[:, j]))
            x = np.log1p(np.divide(E[:, j], ref["bar"], where=ref["bar"] > 0,
                                   out=np.zeros_like(ref["bar"])))
            close(pred, np.clip(ref["b"][:, None] + ref["slope"] *
                                (x - ref["center"]), 0., 1.), 1.e-12)
            self.assertEqual(float(params["slope"][1]), 0.)
            self.assertEqual(float(params["slope"][2]), 0.)
        D[0] = 1.
        params = fit14.energy(*map(t64, (.74 * D, D, E, s)))
        close(params["slope"], 0., 1.e-12)
        close(params["b"], .37)
        # Altering one held-out proxy must not change any other view.
        before = fit14.energy_apply(params, t64(E[:, 0]))
        E[:, 0, 0] += 10.
        after = fit14.energy_apply(params, t64(E[:, 0]))
        close(before[:, 1:], after[:, 1:], 0.)

    def test_reject_invalid(self):
        z = t64([[[0., -torch.inf]]])
        with self.assertRaises(ValueError):
            fit14.beta(z, t64([[[.8, .2]]]))
        with self.assertRaises(ValueError):
            fit14.beta(t64([[[0., float("nan")]]]), t64([[[0., 1.]]]))
        with self.assertRaises(ValueError):
            fit14.head(t64([[1., 2.], [2., 1.]]), t64([1., 1.]), .5)
        with self.assertRaises(ValueError):
            fit14.energy(t64([[1.]]), t64([[-1.]]), t64([[[1.]]]), t64([1.]))

    @unittest.skipUnless(CHECK_CUDA, "use --cuda for a GPU comparison")
    def test_cuda_parity(self):
        if not torch.cuda.is_available():
            self.fail("CUDA requested but unavailable")
        r = self.rng
        z = t64(r.normal(size=(11, 28, 256)))
        p = torch.softmax(1.5 * z + t64(r.normal(size=z.shape)), -1)
        z[1, :, 200:] = -torch.inf
        p[1, :, 200:] = 0.
        p[1] /= p[1].sum(-1, keepdim=True)
        k = t64(r.normal(size=z.shape))
        v = t64(r.normal(size=(8, *z.shape)))
        U = t64(r.normal(size=(50, 28)))
        a = t64(r.normal(size=50))
        D = t64(r.uniform(size=(28, 11)))
        C = 2 * D * t64(r.uniform(size=D.shape))
        E = t64(r.uniform(size=(*D.shape, 7)))
        s = t64(r.uniform(.1, 1., size=28))
        def evaluate(device):
            Z, P, K, V = [x.to(device) for x in (z, p, k, v)]
            B = fit14.beta(Z, P)
            A, _ = fit14.addr(Z, P, B, K, V)
            X, _ = fit14.head((U.T @ U).to(device), (U.T @ a).to(device), .5)
            pars = fit14.energy(*[x.to(device) for x in (C, D, E, s)])
            pred = fit14.energy_apply(pars, E[:, 0].to(device))
            return [x.cpu() for x in [B, A, X, pred, *pars.values()]]
        for cpu, gpu in zip(evaluate("cpu"), evaluate("cuda")):
            close(cpu, gpu)


if __name__ == "__main__":
    torch.set_num_threads(1)
    started = time.perf_counter()
    result = unittest.main(argv=[a for a in sys.argv if a != "--cuda"],
                           verbosity=2, exit=False).result
    print(json.dumps(dict(STATS, seconds=time.perf_counter() - started,
                          passed=result.wasSuccessful(), cuda_requested=CHECK_CUDA)))
    sys.exit(not result.wasSuccessful())
