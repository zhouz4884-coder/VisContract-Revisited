"""R14-Pilot §4.3. Pure single-layout ROT decoder and selector views.

Input: one authenticated low-rate archive (never a Page/Bank/Pack with BF access).
Call inspect_archive() once per archive and source() once per physical owner.
All tensors exposed to the reader have shape [kv_head, visual_row, channel].
Only V is the real value tensor. S, P1..3 and M are selector-only copies.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import math
import re
import struct
from pathlib import Path

import numpy as np
import torch

try:
    import bits  # The frozen R11/A01/deps copy on the controlled runner.
except ModuleNotFoundError:  # CPU-only tests in the source tree.
    _path = Path(__file__).resolve().parents[2] / 'R8' / 'bits.py'
    _spec = importlib.util.spec_from_file_location('_r14_bits', _path)
    bits = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(bits)


SEEDS = (1401, 1402, 1403)
_SHA = re.compile('[0-9a-f]{64}')


def _check(test, message):
    if not test:
        raise ValueError(message)


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _signature(rule):
    return (tuple(rule['owner']), tuple(rule['price']), rule['heads'],
            tuple(rule['sources']['global']))


class _Columns(list):
    """Same per-column tuple format as pack12.split, bound to immutable bytes."""


def inspect_archive(raw: bytes, rule, layout: str, sha=None):
    """Authenticate one ROT archive and validate its logical/physical layout."""
    _check(type(raw) is bytes and len(raw) >= 32, 'expected immutable archive bytes')
    _check(layout in ('12', '21', '22'), 'invalid ROT layout')
    digest = _digest(raw)
    _check(sha is None or sha == digest, 'archive SHA mismatch')
    magic, version, nr, ns, prefix, n, logical, rank = struct.unpack_from('<8i', raw)
    owner, price, heads, glob = _signature(rule)
    _check((magic, version, nr, ns, rank) == (80512, 1, len(owner), len(price), 2),
           'bad ROT header')
    _check(ns > 0 and n > 0 and prefix >= 0 and logical >= 0 and heads > 0,
           'bad archive dimensions')
    _check(set(owner) == set(range(ns)) and set(glob) <= set(owner), 'bad owner mapping')
    offset = 4 * (8 + nr + 5 * ns)
    _check(offset <= len(raw) and struct.unpack_from(f'<{nr}i', raw, 32) == owner,
           'wrong reader map')
    out = _Columns()
    out.sha, out.layout, out.signature = digest, layout, _signature(rule)
    out.s, out.N, out.logical = prefix, n, logical
    view = memoryview(raw)
    for i in range(ns):
        h, d, rows, k, v = struct.unpack_from('<5i', raw, 32 + 4 * nr + 20 * i)
        _check((h, rows, k, v) == (heads, n, int(layout[0]), int(layout[1]))
               and d in (128, 256, 512) and 4 * h * d == price[i],
               'wrong physical source dimensions or bit width')
        sides = []
        for b in (k, v):
            size = 2 * h * (prefix * d + d + n) + h * n * d * b // 8
            block = view[offset:offset + size]
            _check(len(block) == size, 'truncated ROT column')
            sides.append((_digest(block), block, h, d, b))
            offset += size
        out.append(sides)
    _check(offset == len(raw), 'unexpected trailing archive bytes')
    return out


@functools.lru_cache(maxsize=256)
def _rotation(d, owner, side, device):
    # Same signed Sylvester matrix and FP32 rounding as codec10.rot.
    a = np.ones((1, 1), np.float32)
    while len(a) < d:
        a = np.vstack((np.hstack((a, a)), np.hstack((a, -a))))
    signs = np.random.default_rng(81228 + 1009 * owner + side).choice([-1., 1.], d)
    return torch.tensor((signs[:, None] * a) / math.sqrt(d),
                        device=device, dtype=torch.float32)


def _decode(codes, center, gain, owner, side):
    # Keep the original operation order and matmul dtype all the way to BF16.
    matrix = _rotation(codes.size(-1), owner, side, codes.device)
    return (((codes * gain.float()).unsqueeze(0) @ matrix.T)
            + center.float().unsqueeze(0)).bfloat16()[0]


def _x(codes, gain, dtype):
    # Exact direction of the rotated residual before inverse transform. A zero
    # stored (or rounded-to-zero) gain is a zero row, regardless of code signs.
    x = codes.to(dtype)
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return torch.where((gain > 0) & (n > 0), x / n.clamp_min(torch.finfo(dtype).tiny), 0.)


def _fields(block, prefix, n, multiplier, device):
    _, payload, h, d, b = block
    start = prefix * h * d * 2
    stop = start + h * d * 2
    codes_at = stop + 2 * h * n
    fields = torch.frombuffer(bytearray(payload[start:codes_at]), dtype=torch.uint8)
    center = fields[:stop-start].view(torch.bfloat16).reshape(h, 1, d)
    gains = fields[stop-start:].view(torch.float16).reshape(h, n, 1)
    # pack12.scale first multiplies FP32, then rounds the adjusted gain to FP16.
    gain = (gains.float() * multiplier).half()
    _check(bool(torch.isfinite(center).all() and torch.isfinite(gain).all()
                and (gain >= 0).all()), 'invalid ROT center or gain')
    ids = bits.bitread(payload[codes_at:], b).reshape(h, n, d)
    return ids, center.to(device), gain.to(device)


def _permute(values, sha, owner):
    """Independent PCG64 permutations of ascending coordinates, §4.3.

    values contains signed codebook levels in rotation space, before the gain.
    Build the exact compact JSON bytes directly from integer fields and a
    prevalidated lowercase hexadecimal digest. No global RNG or reader index.
    """
    _check(_SHA.fullmatch(sha) is not None, 'invalid seed digest')
    result = np.repeat(values[None], len(SEEDS), axis=0)
    absval = np.abs(values)
    possible_rows = 0
    possible_coords = 0
    for h in range(values.shape[0]):
        prefixes = [f'[{seed},"{sha}",{owner},{h},'.encode('utf-8') for seed in SEEDS]
        for i, row in enumerate(values[h]):
            possible = False
            for sign, mask in ((1, row > 0), (-1, row < 0)):
                coords = np.flatnonzero(mask)
                if coords.size < 2:
                    continue
                levels = absval[h, i, coords]
                if levels.min() == levels.max():
                    continue
                possible = True
                possible_coords += coords.size
                suffix = f'{i},{sign}]'.encode('utf-8')
                for r, prefix in enumerate(prefixes):
                    key = hashlib.sha256(prefix + suffix).digest()
                    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key[:8], 'little')))
                    result[r, h, i, coords] = sign * rng.permutation(levels)
            possible_rows += int(possible)
    return result, possible_rows, possible_coords


def _summary(real_code, real_decoded, code, decoded):
    """Return small device scalars, materialized together by the caller."""
    delta = (code != real_code)
    return torch.stack((
        delta.sum(), delta.any(dim=-1).sum(), (decoded != real_decoded).sum(),
        code.double().square().sum().sqrt(), decoded.double().square().sum().sqrt()
    ))


def _audit(stats, size, rows):
    coordinates, changed_rows, effective, code_norm, norm = stats
    _check(math.isfinite(norm) and math.isfinite(code_norm), 'non-finite view norm')
    return dict(changed=int(coordinates), changed_rows=int(changed_rows),
                decoded_changed=int(effective), change_rate=coordinates / size,
                row_change_rate=changed_rows / rows, decoded_change_rate=effective / size,
                code_norm=code_norm, decoded_norm=norm)


@torch.no_grad()
def source(raw: bytes, owner: int, rule, device, layout: str, fit, sha=None, *,
           columns=None, views=True, xdtype=torch.float64, glob=None, tag=None):
    """Extract one physical source. FIT keys are (side, bits) per routing12c.policy.

    columns can be inspect_archive(...) or pack12.split(...) on these exact bytes.
    Pass views=False to skip the selector variants. No mixed-layout cache, model,
    file handle, dataset handle, or high-precision reference is captured.
    """
    _check(type(owner) is int and 0 <= owner < len(rule['price']), 'bad source id')
    _check(xdtype in (torch.float64, torch.float32), 'invalid feature dtype')
    if not isinstance(columns, _Columns):
        # Independently bind pack12 columns if the caller supplied those.
        checked = inspect_archive(raw, rule, layout, sha)
        if columns is not None:
            _check(len(columns) == len(checked)
                   and [b[0] for b in columns[owner]] == [b[0] for b in checked[owner]],
                   'pack12 column identity mismatch')
        columns = checked
    _check(columns[owner][0][1].obj is raw and columns.layout == layout
           and (sha is None or columns.sha == sha) and columns.signature == _signature(rule),
           'columns do not match input archive')
    sha = columns.sha
    glob0 = rule['sources']['global']
    _check(glob is None or set(glob) == set(glob0), 'GLOBAL policy mismatch')
    multipliers = [float(fit[t, int(b)]) if owner in glob0 else 1.
                   for t, b in enumerate(layout)]
    _check(all(math.isfinite(x) and x > 0 for x in multipliers), 'invalid FIT')
    sides = columns[owner]
    n = columns.N
    _, _, h, width, _ = sides[0]
    result = {}
    meta = dict(sha=sha, owner=owner, layout=layout, tag=tag, N=n,
                signature=columns.signature, xdtype=xdtype)
    audit = dict(sha=sha, owner=owner, layout=layout, N=n, heads=h, width=width,
                 s=columns.s, logical=columns.logical, global_fit=owner in glob0,
                 multipliers=multipliers, columns=[b[0] for b in sides])
    for t, key in enumerate(('K', 'V')):
        ids, center, gain = _fields(sides[t], columns.s, n, multipliers[t], device)
        levels = bits.codebook(sides[t][-1])
        vals = levels[ids]
        code = torch.from_numpy(vals).to(device)
        result[key] = _decode(code, center, gain, owner, t)
        result['XK' if t == 0 else 'XF'] = _x(code, gain, xdtype)
        meta[key + 'center'] = center
        meta[key + 'gain'] = gain
        meta[key + 'ids'] = torch.from_numpy(ids).to(device)
    # Use row-independent codebook RMS, NOT the observed amplitudes of this page.
    meta['levels'] = torch.as_tensor(levels, device=device)
    stats = {'F': _summary(code, result['V'], code, result['V'])}
    if views:
        rms = math.sqrt(float(np.mean(np.square(levels.astype(np.float64)))))
        s_code = torch.copysign(torch.full_like(code, rms), code)
        if layout[1] == '1':
            # Sign-only codebooks have no nonconstant group to permute.
            perm = code.expand(len(SEEDS), *code.shape)
            rows = coords = 0
        else:
            pcodes, rows, coords = _permute(vals, sha, owner)
            perm = torch.from_numpy(pcodes).to(device)
        audit.update(permutable_rows=rows, permutable_coords=coords, rms=rms)
        for name, variant in zip(('S', 'P1', 'P2', 'P3'), (s_code, *perm.unbind())):
            result[name] = _decode(variant, center, gain, owner, 1)
            result['X' + name] = _x(variant, gain, xdtype)
            stats[name] = _summary(code, result['V'], variant, result[name])
    nums = torch.stack(list(stats.values()) + [
        torch.stack([result['K'].double().norm(), meta['Kgain'].double().norm(),
                     gain.double().norm(), (meta['Kgain'] == 0).sum(), (gain == 0).sum()])
    ]).tolist()
    _check(all(math.isfinite(z) for z in nums[-1]), 'non-finite ROT decode')
    audit.update(Knorm=nums[-1][0], Kgain_norm=nums[-1][1], Vgain_norm=nums[-1][2],
                 Kzero=int(nums[-1][3]), Vzero=int(nums[-1][4]))
    for key, stat in zip(stats, nums):
        audit[key] = _audit(stat, h * n * width, h * n)
        if key.startswith('P'):
            audit[key]['seed'] = SEEDS[int(key[1])-1]
            audit[key]['permutable_change_rate'] = stat[0] / coords if coords else 0.
    if views and layout[1] == '1':
        _check(all(audit[key]['changed'] == audit[key]['decoded_changed'] == 0
                   for key in ('S', 'P1', 'P2', 'P3')), 'V1 view mismatch')
    result.update(meta=meta, audit=audit)
    return result


def choose_donor(sha, N, train):
    """Pick only from the caller's fold-locked, same-model CAL training manifest.

    train contains dicts with N and sha, plus optional caller-specific IDs.
    Each CAL parent is bound to one archive by the outer guard.
    """
    _check(_SHA.fullmatch(sha) is not None and N > 0, 'invalid recipient')
    valid = []
    for row in train:
        _check(_SHA.fullmatch(row['sha']) is not None and row['N'] > 0,
               'invalid training manifest entry')
        if row['sha'] != sha:
            valid.append(row)
    _check(len({r['sha'] for r in valid}) == len(valid), 'duplicate training archive')
    _check(valid, 'M missing eligible CAL donor')
    return min(valid, key=lambda r: (abs(r['N'] - N), r['sha']))


@torch.no_grad()
def mismatch(src, donor):
    """M takes donor magnitudes only. Accept source results or their meta fields."""
    a, b = src.get('meta', src), donor.get('meta', donor)
    _check(a['sha'] != b['sha'], 'M requires a different CAL parent')
    _check(all(a[key] == b[key] for key in ('layout', 'tag', 'signature', 'owner')),
           'M model, owner or layout mismatch')
    device = a['Vids'].device
    n, m = a['N'], b['N']
    # Exact floor((i + 1/2) * m / n), independent of floating point rounding.
    rows = ((2 * torch.arange(n, device=device) + 1) * m) // (2 * n)
    donor_ids = b['Vids'].index_select(1, rows.to(b['Vids'].device)).to(device)
    real = a['levels'][a['Vids'].long()]
    changed = torch.copysign(a['levels'][donor_ids.long()], real)
    center, gain = a['Vcenter'], a['Vgain']
    decoded = _decode(changed, center, gain, a['owner'], 1)
    original = (src['V'] if 'V' in src else _decode(real, center, gain, a['owner'], 1))
    audit = _audit(_summary(real, original, changed, decoded).tolist(),
                   changed.numel(), n * changed.shape[0])
    audit.update(sha=a['sha'], donor_sha=b['sha'], N=n, donor_N=m,
                 length_ratio=m/n, length_diff=abs(m-n), owner=a['owner'],
                 layout=a['layout'], tag=a['tag'], mapping='floor((2*i+1)*donor_N/(2*N))')
    return dict(M=decoded, XM=_x(changed, gain, a['xdtype']), auditM=audit)
