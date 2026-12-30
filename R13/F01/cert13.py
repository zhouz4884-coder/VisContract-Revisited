"""Independent CPU certificate for a single R13 ordered head.

No imports from the experiment. The given float64 values are interpreted
exactly as dyadic rationals. All face solves, convexity checks, residuals
and support bounds use integers. Only the final JSON display rounds to
binary64, and the bound endpoints are rounded outwards.

The S/HHL/LLL anchor with least error initializes the search direction.
An anchor computed by a previous floating point reduction is not assumed
to be an exact hull point. Every reported Q upper bound uses a convex
combination of actual prefix vertices and (if present) the text vertex.
"""
from __future__ import annotations

from fractions import Fraction as F
import math

import numpy as np


_LIMIT = 4096
_REL = 10 ** 7


def _require(ok, detail):
    if not ok:
        raise ArithmeticError(detail)


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def _sub(x, y):
    return [a - b for a, b in zip(x, y)]


def _outward(q, up):
    z = float(q)
    if (F(z) < q if up else F(z) > q):
        z = math.nextafter(z, math.inf if up else -math.inf)
    if not math.isfinite(z):
        raise ArithmeticError("nonfinite JSON bound")
    return z


def _integer_inputs(VL, *vectors):
    V = np.asarray(VL, dtype=np.float64)
    if V.ndim != 2 or min(V.shape) < 1:
        raise ValueError("VL must be a nonempty visible [N,D] array")
    n, d = V.shape
    if any(np.shape(a) != (d,) for a in vectors):
        raise ValueError("all head vectors must be one-dimensional")
    a = np.concatenate((V, np.asarray(vectors, dtype=np.float64)))
    if not np.isfinite(a).all():
        raise ValueError("non-finite input")
    # as_integer_ratio returns powers of two in the denominator. Convert
    # through Python floats/ints to avoid any fixed-width integer products.
    ratios = [x.as_integer_ratio() for x in a.ravel().tolist()]
    unit = max(q for _, q in ratios)
    values = np.fromiter((p * (unit // q) for p, q in ratios), count=len(ratios), dtype=object)
    z = values.reshape(a.shape)
    return unit, z[:n], *z[n:].tolist()


def _triangle(T, U, M):
    """Project zero onto S. Coordinates are scaled and translated by -y."""
    h = _sub(M, U)
    # Equal denominator 2 enables exact edge and plane solves.
    v = [[2 * a + b for a, b in zip(U, h)], [2 * a + 4 * b for a, b in zip(U, h)]]
    if T is not None:
        v.append([2 * a for a in T])
    candidates = []

    def add(point, den):
        candidates.append((F(_dot(point, point), den * den), point, den))

    for i, a in enumerate(v):
        add(a, 2)
        for b in v[:i]:
            e = _sub(b, a)
            den = _dot(e, e)
            num = -_dot(a, e)
            if 0 < num < den:
                add([den * x + num * z for x, z in zip(a, e)], 2 * den)
    if T is not None:
        a, b, c = v
        e, f = _sub(b, a), _sub(c, a)
        ee, ef, ff = _dot(e, e), _dot(e, f), _dot(f, f)
        ze, zf = -_dot(a, e), -_dot(a, f)
        det = ee * ff - ef * ef
        p, q = ze * ff - zf * ef, zf * ee - ze * ef
        if det > 0 and min(p, q, det - p - q) >= 0:
            add([det*x+p*u+q*w for x, u, w in zip(a, e, f)], 2 * det)
    return min(candidates, key=lambda z: z[0])


class _Hull:
    """Vertex r is B_r/q_r in translated integer units.

    r=0 is text, r>0 is the low-gain prefix r, and r<0 is the
    high-gain prefix -r. Prefix products use Python integer object arrays.
    """
    def __init__(self, V, t, mu, y):
        self.u = _sub(mu, y)
        self.t = None if t is None else _sub(t, y)
        self.P = (V - np.array(mu, dtype=object)).cumsum(axis=0, dtype=object)
        self.cache = {}

    def atom(self, r):
        if r not in self.cache:
            if r == 0:
                _require(self.t is not None, "invalid text vertex")
                item = self.t, 1
            else:
                n = abs(r)
                q, gain = (2 * n, 1) if r > 0 else (n, 2)
                item = ([q * a + gain * b for a, b in zip(self.u, self.P[n - 1])], q)
            self.cache[r] = item
        return self.cache[r]

    def support(self, direction):
        # All gains are positive, so the minimum over j is shared by
        # both gains. Compare prefix ratios by exact cross multiplication.
        prod = self.P @ np.array(direction, dtype=object)
        j, best = 1, prod[0]
        for i, z in enumerate(prod[1:], 2):
            if z * j < best * i:
                j, best = i, z
        r = j if best >= 0 else -j
        b, q = self.atom(r)
        dot = _dot(b, direction)
        if self.t is not None:
            text = _dot(self.t, direction)
            if text * q < dot:
                r, dot, q = 0, text, 1
        return r, dot, q


def _divide(z, den):
    q, r = divmod(z, den)
    _require(not r, "nonintegral adjugate update")
    return q


def _symmetric(values, n):
    a = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            a[i][j] = a[j][i] = values(i, j)
    return a


class _Face:
    """Exact Wolfe face correction with fraction-free KKT updates.

    With columns B_i and denominators q_i, solve min ||B beta||^2
    subject to q' beta=1. The bordered Gram inverse is A/den where
    den is minus its determinant. The first column gives (-E, beta).
    Insertion/downdate formulae are exact integer adjugate identities.
    """
    def __init__(self, hull, first):
        self.hull = hull
        self.ids = [first]
        b, q = hull.atom(first)
        self.A = [[-_dot(b, b), q], [q, 0]]
        self.den = q * q
        self.drops = 0
        self.widest = 1

    def _insert(self, new):
        _require(new not in self.ids, "repeated entering atom")
        a, den = self.A, self.den
        v, q = self.hull.atom(new)
        col = [q] + [_dot(v, self.hull.atom(i)[0]) for i in self.ids]
        h = [_dot(row, col) for row in a]
        s = den * _dot(v, v) - _dot(col, h)
        _require(s > 0, "entering atom must expand affine span")
        m = len(a)
        z = _symmetric(lambda i, j: _divide(a[i][j] * s + h[i] * h[j], den), m)
        for row, b in zip(z, h):
            row.append(-b)
        z.append([-b for b in h] + [den])
        self.ids.append(new)
        self.A, self.den = z, s
        self.widest = max(self.widest, m)

    def _drop(self, ith):
        a, den = self.A, self.den
        id0 = ith + 1
        pivot = a[id0][id0]
        _require(pivot > 0, "nonpositive deletion pivot")
        keep = [i for i in range(len(a)) if i != id0]
        def element(i, j):
            r, c = keep[i], keep[j]
            return _divide(a[r][c] * pivot - a[r][id0] * a[id0][c], den)
        self.A = _symmetric(element, len(keep))
        self.den = pivot
        self.ids.pop(ith)
        self.drops += 1

    def correct(self, entering):
        cur = [row[0] for row in self.A[1:]] + [0]
        self._insert(entering)
        while True:
            target = [row[0] for row in self.A[1:]]
            neg = [j for j, z in enumerate(target) if z < 0]
            if not neg:
                return
            # The first boundary minimizes cur[j]/(-target[j]). The
            # current and target common denominators cancel from this test.
            p = neg[0]
            for j in neg[1:]:
                if cur[j] * (-target[p]) < cur[p] * (-target[j]):
                    p = j
            cur = [a * (-target[p]) + b * cur[p] for a, b in zip(cur, target)]
            _require(cur[p] == 0 and min(cur) >= 0, "infeasible boundary step")
            cur.pop(p)
            g = math.gcd(*cur)
            _require(g > 0, "empty feasible simplex")
            cur = [v // g for v in cur]
            self._drop(p)

    def primal(self):
        atoms = [self.hull.atom(r) for r in self.ids]
        beta = [row[0] for row in self.A[1:]]
        _require(min(beta) >= 0, "negative coefficient")
        _require(sum(q * w for (_, q), w in zip(atoms, beta)) == self.den, "mass not one")
        point = [sum(w * u for w, u in zip(beta, axis)) for axis in zip(*(b for b, _ in atoms))]
        ss = _dot(point, point)
        _require(ss == -self.A[0][0] * self.den, "inconsistent residual")
        return point, ss, F(-self.A[0][0], self.den)


def _short(v):
    # Any dual vector gives a valid separating plane. A shorter integer
    # vector is cheaper to dot with thousands of rows; retain 160 high bits.
    shift = max(abs(x).bit_length() for x in v) - 160
    return v if shift <= 0 else [x >> shift for x in v]


def cert(VL, t, mu, mLL, y, lll, hhl):
    """JSON-ready single-head Q certificate. Pass t=None only without text."""
    bare = t is None
    if bare:
        t = np.zeros_like(y)
    unit, v, t, mu, m, target, low, high = _integer_inputs(VL, t, mu, mLL, y, lll, hhl)
    unit2 = unit * unit
    hull = _Hull(v, None if bare else t, mu, target)
    es, svec, _ = _triangle(hull.t, hull.u, _sub(m, target))
    a, b = _sub(low, target), _sub(high, target)
    el, eh = F(_dot(a, a)), F(_dot(b, b))
    name, _, direction = min([('S', es, svec), ('HHL', eh, b), ('LLL', el, a)], key=lambda p: p[1])
    degenerate = es * 10 ** 12 <= max(unit2, _dot(target, target), _dot(low, low))
    first, _, _ = hull.support(_short(direction))
    face = _Face(hull, first)
    lb, previous = F(0), None
    # One search step for the initial anchor-direction support point.
    for steps in range(1, _LIMIT + 1):
        point, ss, ub = face.primal()
        _require(previous is None or ub < previous, "no primal progress")
        if ss == 0:
            _require(lb == 0, "positive bound at exact membership")
            break
        dual = _short(point)
        entering, dot, q = hull.support(dual)
        if dot > 0:
            lb = max(lb, F(dot * dot, q * q * _dot(dual, dual)))
        _require(lb <= ub, "contradictory certificate")
        if (ub - lb) * (_REL * 10) <= es or steps == _LIMIT:
            break
        z, q = hull.atom(entering)
        if _dot(z, point) * face.den >= ss * q:
            # Exact direction for close ties or a fully optimal face.
            entering, dot, q = hull.support(point)
            if dot > 0:
                lb = max(lb, F(dot * dot, q * q * ss))
            _require(lb <= ub, "contradictory exact support")
            if (ub - lb) * (_REL * 10) <= es:
                break
            _require(dot * face.den < ss * q, "missing strict descent")
        previous = ub
        face.correct(entering)
    lo = _outward(lb / unit2, False)
    hi = _outward(ub / unit2, True)
    wide = (F(hi) - F(lo)) * unit2
    rel = _outward(wide / es, True) if es else None
    passed = not degenerate and wide * _REL <= es
    return dict(ES=float(es / unit2), E12=float(el / unit2), E_HHL=float(eh / unit2),
                lower=lo, upper=hi, gap_over_ES=rel, gap=_outward(wide / unit2, True),
                rtol=1. / _REL, steps=steps, converged=bool(passed), degenerate=bool(degenerate),
                initial_direction=name, active=len(face.ids), max_active=face.widest, drops=face.drops,
                feasible=True, exact_support=True, arithmetic="integer_KKT_outward_float64",
                status="S_near_zero" if degenerate else "relative_to_ES" if passed else "iteration_limit")
