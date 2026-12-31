"""Synthetic CPU tests. Run python -B R14/Pilot01/test_view14.py.

Use the old codec and packer verbatim, stubbing their data-loading imports.
No archive, allow-list, bank, model, or device access.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import view14 as views

ROOT = Path(__file__).resolve().parents[2]
CPU = torch.device('cpu')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def legacy():
    """Only numeric routines, with all old module-level data reads disabled."""
    base, guard = ModuleType('base10'), ModuleType('guard12')
    base.H = guard.H = digest
    with patch.dict(sys.modules, base10=base, bits=views.bits, guard12=guard,
                    external12=ModuleType('external12')):
        codec = load('codec10', 'R10/codec10.py')
        sys.modules['codec10'] = codec
        packer = load('pack12', 'R12/F01/pack12.py')
    return codec, packer


codec, packer = legacy()
FIT = {(0, 1): 1.25, (1, 2): 1.125, (0, 2): 0.8, (1, 1): 1.75}


def synthetic(n, seed, layout='12'):
    rng = torch.Generator().manual_seed(seed)
    dims = [128, 256, 512]
    h, s = 2, 3
    rule = dict(owner=[0, 1, 2, 1], heads=h, price=[4*h*d for d in dims],
                sources={'global': [1, 2]})
    full = [tuple(torch.randn(1, h, s + n, d, generator=rng).bfloat16()
                  for _ in range(2)) for d in dims]
    for side in full[0]:
        side[:, 1, s:] = 0.5  # zero centered residual and zero gains
    p = SimpleNamespace(N=n, s=s, start=n+s, delta=-1, full=full, model=SimpleNamespace(rule=rule))
    spec = [list(map(int, layout)) for _ in full]
    buf, counts = codec.Shelf(p).encode(spec, 'LS')
    info = dict(bytes=len(buf), layout=spec, sha=digest(buf), by_source=counts,
                header=len(buf)-sum(counts))
    old = packer.Pack(buf, info, p, 'rot')
    columns = views.inspect_archive(buf, rule, layout, info['sha'])
    out = [views.source(buf, i, rule, CPU, layout, FIT, info['sha'],
                        columns=columns, tag='synthetic') for i in range(len(full))]
    return buf, rule, out, old


def reference_codes(src):
    a = src['meta']
    return a['levels'][a['Vids'].long()]


def reference_x(v, gain):
    y = (v.double() * gain.double())
    return y / y.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-30)


class Views(unittest.TestCase):
    def test_real_codec_endpoints_and_P(self):
        for layout in ('12', '21', '22'):
            raw, rule, sources, old = synthetic(7, 141, layout)
            for i, src in enumerate(sources):
                a = src['meta']
                for t, key in enumerate(('K', 'V')):
                    g = FIT[t, int(layout[t])] if i in (1, 2) else 1.
                    self.assertTrue(torch.equal(src[key], old.col(i, t, g)[0, :, 3:]))
                    ids = a[key+'ids'].long()
                    u = torch.tensor(views.bits.codebook(int(layout[t])))[ids]
                    torch.testing.assert_close(src['XK' if not t else 'XF'],
                                               reference_x(u, a[key+'gain']), rtol=1e-13, atol=1e-13)
                v = reference_codes(src)
                gain, center = a['Vgain'], a['Vcenter']
                rms = a['levels'].double().square().mean().sqrt().float()
                expected = v.sign() * rms
                self.assertTrue(torch.equal(codec.inflate(center, expected, gain, i, 1), src['S']))
                torch.testing.assert_close(src['XS'], reference_x(expected, gain), rtol=1e-13, atol=1e-13)
                for pi, seed in enumerate((1401, 1402, 1403), 1):
                    reference = v.clone()
                    for head in range(v.size(0)):
                        for j in range(v.size(1)):
                            for sign in (-1, 1):
                                groups = [seed, digest(raw), i, head, j, sign]
                                key = json.dumps(groups, separators=(',', ':')).encode('utf-8')
                                value = int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')
                                rng = np.random.default_rng(value)
                                row = reference[head, j]
                                idx = torch.where(row.sign() == sign)[0]
                                row[idx] = sign * torch.from_numpy(rng.permutation(row[idx].abs().numpy()))
                    p = 'P'+str(pi)
                    self.assertTrue(torch.equal(src[p], codec.inflate(center, reference, gain, i, 1)))
                    torch.testing.assert_close(src['X'+p], reference_x(reference, gain),
                                               rtol=1e-13, atol=1e-13)
                    self.assertEqual(src['audit'][p]['changed'], int((reference != v).sum()))
                    self.assertEqual(src['audit'][p]['seed'], seed)
                    if layout == '21':
                        self.assertTrue(torch.equal(src['S'], src[p]))
                        self.assertTrue(torch.equal(src['XS'], src['XF']))
                    else:
                        self.assertGreater(src['audit'][p]['permutable_change_rate'], 0.)
                json.dumps(src['audit'], allow_nan=False)
            self.assertEqual(sources[0]['XK'][1].count_nonzero(), 0)
            self.assertEqual(sources[0]['XP2'][1].count_nonzero(), 0)
            by_reader = [sources[i] for i in rule['owner']]
            self.assertIs(by_reader[1], by_reader[3])
            other = views.source(raw, 1, rule, CPU, layout, FIT, columns=old.cols)
            self.assertTrue(torch.equal(other['P3'], by_reader[1]['P3']))

    def test_M_length_sign_scale_and_fold(self):
        for layout in ('12', '21'):
            for n, m in [(5, 8), (7, 3), (4, 4)]:
                _, _, sources, _ = synthetic(n, 22, layout)
                _, _, donors, _ = synthetic(m, 23, layout)
                for src, other in zip(sources, donors):
                    a = src['meta']
                    initial = src['V'].clone()
                    out = views.mismatch(src, other['meta'])
                    idx = np.floor((np.arange(n)+0.5)*m/n).astype(int)
                    expected = reference_codes(src).sign() * reference_codes(other)[:, idx].abs()
                    self.assertTrue(torch.equal(out['M'], codec.inflate(a['Vcenter'], expected,
                                                                         a['Vgain'], a['owner'], 1)))
                    torch.testing.assert_close(out['XM'], reference_x(expected, a['Vgain']),
                                               rtol=1e-13, atol=1e-13)
                    self.assertTrue(torch.equal(src['V'], initial))
                    self.assertEqual(out['auditM']['donor_sha'], other['meta']['sha'])
                    if layout == '21':
                        self.assertTrue(torch.equal(out['M'], src['V']))
                with self.assertRaises(ValueError):
                    views.mismatch(sources[0], sources[0])
                with self.assertRaises(ValueError):
                    views.mismatch(sources[0], donors[1])
        train = [dict(sha=k * 64, N=n) for k, n in [('c', 5), ('b', 6), ('a', 4), ('0', 9)]]
        self.assertIs(views.choose_donor('c'*64, 5, train), train[2])
        with self.assertRaises(ValueError):
            views.choose_donor('c'*64, 5, train[:1])

    def test_rejection(self):
        raw, rule, src, old = synthetic(4, 19)
        with self.assertRaises(ValueError):
            views.inspect_archive(raw, rule, '21')
        with self.assertRaises(ValueError):
            views.inspect_archive(raw, rule, '12', '0'*64)
        with self.assertRaises(ValueError):
            views.inspect_archive(raw[:-1], rule, '12')
        with self.assertRaises(ValueError):
            views.inspect_archive(raw, dict(rule, owner=[0, 1, 2, 2]), '12')
        with self.assertRaises(ValueError):
            views.source(raw, 1, rule, CPU, '12', FIT, glob=[0])
        with self.assertRaises(ValueError):
            views.source(raw, 1, rule, CPU, '12', FIT, columns=old.cols[::-1], sha='0'*64)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
