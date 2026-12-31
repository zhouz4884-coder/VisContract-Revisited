"""Independent R14-Pilot §7.3 replay, using only anonymous CAL vectors.

Call check(screen, gate) on the exact input and raw gate output. Run without
arguments for synthetic differential tests. In normal use no reference code
is imported. This recomputes the arithmetic, not the input-permission audit.
"""
from __future__ import annotations

import json
import math
from numbers import Real

import numpy as np


# Transcribed from Goal.md, including the tie priority and printed arm order.
_MENU = (
    ('ADDR', 'dF', 'raw half full layer head dK dKN dS dP dM'),
    ('COST', 'SF', 'raw half full layer head dK dKN dS dF SS SP SM'),
    ('BOTH', 'FF', 'raw half full layer head dK dKN dS dF SS SF FS PF MF FP FM'),
    ('ENERGY', 'eF', 'raw half full layer head dK dKN dS dF eK eS eP eM'),
)
_L = ('raw half full layer head dK dKN dS dP dM dF SS SF FS FF SP SM FP FM PF MF '
      'eK eS eP eM eF oracle').split()
_POS = 'raw full dK dKN dS dP dM dF'.split()
_COMMON_LINE = 'raw half full layer SS SF FS FF SP SM FP FM PF MF eK eS eP eM eF'.split()
_PARENTS = list(range(12))
_TOL = 1e-11


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _values(v, name, signed=False):
    x = np.asarray(v)
    _require(x.shape == (12,) and x.dtype.kind in 'iuf', name + ': 12 numeric entries required')
    x = x.astype(np.float64)
    _require(np.isfinite(x).all(), name + ': non-finite')
    _require(signed or (x >= -1e-12).all(), name + ': negative loss')
    return x


def _one_model(row, model):
    _require(row['j'] == _PARENTS and all(type(i) is int for i in row['j']),
             model + ': CAL indexing')
    _require(row['audit_ok'] is True, model + ': audit not closed')
    tables, eps, log = {}, {}, {}

    def parse(metric, names):
        values = row[metric]
        _require(isinstance(values, dict) and set(values) == set(names),
                 model + ': unexpected arms for ' + metric)
        err = row['err'][metric]
        _require(type(err) in (int, float) and err >= 0 and math.isfinite(err * 10.),
                 model + ': invalid uncertainty for ' + metric)
        eps[metric] = max(1e-9, err * 10.)
        tables[metric] = {k: _values(values[k], metric + '.' + k) for k in names}

    def score(key, g, metric='L'):
        """Recompute means by compensated summation and explicit parent deletion."""
        _require(key not in log and np.isfinite(g).all(), 'duplicate or invalid contrast ' + key)
        tol = eps[metric]
        best = int(np.argmax(g))
        mean = math.fsum(g) / len(g)
        drop = math.fsum(float(v) for i, v in enumerate(g) if i != best) / (len(g) - 1)
        wins = int(np.count_nonzero(g > tol))
        losses = int(np.count_nonzero(g < -tol))
        reasons = []
        if mean <= tol:
            reasons.append('mean<=epsilon')
        if drop <= tol:
            reasons.append('drop_best<=epsilon')
        req = dict(mean=mean, drop_best=drop, wins=wins, **{'pass': not reasons})
        log[key] = dict(req, g=g.tolist(), metric=metric, epsilon=tol,
                        best_j=best, best_delta=float(g[best]), ties=len(g)-wins-losses,
                        losses=losses, reasons=reasons)
        return req

    def contrasts(route, metric, candidate, controls):
        table = tables[metric]
        details = {}
        for k in controls:
            details[k] = score(f'{route}/{metric}/{k}-{candidate}',
                               table[k] - table[candidate], metric)
        return {'details': details, 'pass': all(d['pass'] for d in details.values())}

    parse('L', _L)
    parse('KLpos', _POS)
    losses = tables['L']
    for arm in _COMMON_LINE:
        _require(np.all(losses[arm] + eps['L'] >= losses['oracle']),
                 model + ': invalid common-step oracle for ' + arm)
    room = score('room/layer-oracle', losses['layer'] - losses['oracle'])
    routes = {}
    word_status = 'not_triggered'
    for name, candidate, arm_text in _MENU:
        controls = arm_text.split()
        local = contrasts(name, 'L', candidate, controls)
        route = routes[name] = {'local': local}
        tests = [local['pass']]
        if name == 'ADDR':
            pos = contrasts(name, 'KLpos', candidate, _POS[:-1])
            route['position'] = pos
            tests.append(pos['pass'])
            eligible = pos['pass'] and not local['pass']
            route['need_word'] = eligible and 'KLword' not in row
            if route['need_word']:
                word_status = 'pending'
            if 'KLword' in row:
                _require(eligible, model + ': unsolicited KLword fallback')
                parse('KLword', controls + [candidate])
                route['word'] = contrasts(name, 'KLword', candidate, controls)
                tests[0] = route['word']['pass']
                word_status = 'rescued' if tests[0] else 'failed'
        else:
            tests.append(room['pass'])
            if name in ('COST', 'BOTH'):
                field = 'ndS' if name == 'COST' else 'ndF'
                nd = score(name + '/' + field, _values(row[field], field, signed=True))
                route['nondegenerate'] = nd
                tests.append(nd['pass'])
            if name == 'BOTH':
                # Signed difference of the two conditional cost effects.
                effect = (losses['FS'] - losses['FF']) - (losses['SS'] - losses['SF'])
                interaction = score('BOTH/FS+SF-SS-FF', effect)
                route['interaction'] = interaction
                tests.append(interaction['pass'])
        route['pass'] = all(tests)
    model_gate = dict(routes=routes, room=room, eps_L=eps['L'], eps_KLpos=eps['KLpos'])
    extras = dict(comparisons=log, eps=eps, word_status=word_status,
                  failed_comparisons=[key for key, v in log.items() if not v['pass']],
                  primary_scores={})
    return model_gate, extras


def _replay(screen):
    _require(screen['schema'] == 'r14-cal-v1' and set(screen['models']) == {'B', 'Q'},
             'invalid schema/models')
    table, extras = {}, {}
    for m in ('B', 'Q'):
        table[m], extras[m] = _one_model(screen['models'][m], m)
    pending = [m for m in table if extras[m]['word_status'] == 'pending']
    per_route = {r: [m for m in table if table[m]['routes'][r]['pass']] for r, _, _ in _MENU}
    counts = {k: len(v) for k, v in per_route.items()}
    result = dict(models=table, need_word=pending, status='NO_ROUTE', selected=None)
    if pending:
        result['status'] = 'NEED_CAL_WORD_KL'
    elif any(counts.values()):
        n = max(counts.values())
        winner, candidate, controls = next(a for a in _MENU if counts[a[0]] == n)
        options = 'raw half full layer head dK dKN dS'.split()
        if winner == 'ENERGY':
            options.extend(['eK', 'eS'])
        elif winner in ('COST', 'BOTH'):
            options.append('SS')
        anchor = {}
        for m in table:
            raw = screen['models'][m]['L']
            means = {k: math.fsum(raw[k]) / 12 for k in options}
            limit = min(means.values()) + table[m]['eps_L']
            anchor[m] = next(k for k in options if means[k] <= limit)
            extras[m]['primary_scores'] = means
        result.update(status='RUN_DEV', selected=winner, candidate=candidate,
                      mandatory=controls.split(), anchor=anchor, passed_models=per_route[winner])
    return result, extras, counts


def _verify(expected, actual, path, errors):
    """Require exact categorical agreement and strict absolute numeric tolerance."""
    if isinstance(expected, dict):
        _require(isinstance(actual, dict) and set(expected) == set(actual),
                 path + ': different fields')
        for key in expected:
            _verify(expected[key], actual[key], path + '.' + key, errors)
    elif isinstance(expected, list):
        _require(isinstance(actual, list) and len(expected) == len(actual),
                 path + ': different array')
        for i, item in enumerate(expected):
            _verify(item, actual[i], f'{path}[{i}]', errors)
    elif type(expected) is float:
        _require(isinstance(actual, Real) and not isinstance(actual, bool)
                 and math.isfinite(actual), path + ': expected finite number')
        diff = abs(expected - actual)
        _require(diff <= _TOL, f'{path}: expected {expected}, got {actual}')
        errors.append(float(diff))
    else:
        _require(type(actual) is type(expected) and actual == expected,
                 f'{path}: expected {expected!r}, got {actual!r}')


def check(screen, gate):
    """Recompute all controls and verify the entire, unmodified R14_Gates result."""
    result, extras, counts = _replay(screen)
    errors = []
    _verify(result, gate, 'gate', errors)
    for m, extra in extras.items():
        result['models'][m].update(extra)
    result.update(verified=True, counts=counts, schema='r14-independent-cal-v1',
                  numeric_fields=len(errors), max_abs_difference=max(errors, default=0.),
                  tolerance=_TOL)
    return result


def selftest():
    """Only the synthetic test imports the original implementation."""
    from copy import deepcopy
    import R14_Gates

    def vec(x):
        return [float(x)] * 12

    def mock():
        L = {name: vec(2) for name in _L}
        L['oracle'] = vec(.1)
        return dict(j=_PARENTS.copy(), L=L, KLpos={key: vec(2) for key in _POS},
                    ndS=vec(0), ndF=vec(0), audit_ok=True, err=dict(L=0., KLpos=0.))

    count = 0
    def test(b, q, expected):
        nonlocal count
        data = dict(schema='r14-cal-v1', models={'B': b, 'Q': q})
        gate = R14_Gates.screen(data)
        outcome = check(data, gate)
        _require((outcome['selected'] or outcome['status']) == expected, 'wrong synthetic outcome')
        json.dumps(outcome, allow_nan=False)
        count += 1
        return data, gate

    b, q = mock(), mock()
    test(b, q, 'NO_ROUTE')
    b['KLpos']['dF'] = vec(.9)
    test(b, q, 'NEED_CAL_WORD_KL')
    b['KLword'] = {k: vec(2) for k in _MENU[0][2].split() + ['dF']}
    b['err']['KLword'] = 1e-10
    test(b, q, 'NO_ROUTE')
    b['KLword']['dF'] = vec(1.)
    test(b, q, 'ADDR')
    del b['KLword']
    b['L']['dF'] = vec(1.)
    b['L']['oracle'] = vec(2)
    test(b, q, 'ADDR')
    c = mock()
    c['L']['SF'] = vec(1)
    c['ndS'] = vec(.8)
    c['L']['SS'] = vec(1.5)
    test(b, c, 'ADDR')
    _, winner = test(c, q, 'COST')
    _require(winner['anchor']['B'] == 'SS', 'COST anchor')
    c['ndS'] = vec(0)
    test(c, q, 'NO_ROUTE')
    c['L']['FF'] = vec(.5)
    c['ndF'] = vec(.1)
    test(c, q, 'BOTH')
    c['L']['SS'] = vec(3.)
    test(c, q, 'NO_ROUTE')
    e = mock()
    e['L']['eF'][0] = .2
    test(e, q, 'NO_ROUTE')
    e['L']['eF'] = vec(.4)
    e['L']['eS'] = vec(1.8)
    e['L']['eK'] = vec(1.8 + 1e-10)
    b['L']['oracle'] = vec(.1)
    b['L']['eF'] = vec(.2)
    data, gate = test(b, e, 'ENERGY')
    _require(gate['anchor']['Q'] == 'eK', 'ENERGY anchor epsilon tie')
    bad = deepcopy(gate)
    bad['models']['Q']['routes']['ENERGY']['local']['details']['eS']['mean'] += 2e-11
    other = deepcopy(gate)
    other['anchor']['Q'] = 'eS'
    for altered in (bad, other):
        try:
            check(data, altered)
        except ValueError:
            continue
        raise AssertionError('altered gate accepted')
    rng = np.random.default_rng(1401)
    for _ in range(100):
        pair = [mock(), mock()]
        for row in pair:
            for name in _L:
                row['L'][name] = rng.uniform(.2, 5., size=12).tolist()
            row['L']['oracle'] = vec(.05)
            row['ndS'], row['ndF'] = rng.standard_normal((2, 12)).tolist()
            for name in _POS:
                row['KLpos'][name] = rng.uniform(.2, 5., size=12).tolist()
        obj = dict(schema='r14-cal-v1', models=dict(zip(('B', 'Q'), pair)))
        check(obj, R14_Gates.screen(obj))
        count += 1
    return dict(synthetic=True, verified=count, altered_rejected=2)


if __name__ == '__main__':
    print(json.dumps(selftest(), allow_nan=False))
