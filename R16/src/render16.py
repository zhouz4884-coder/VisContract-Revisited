"""R16 input-only rendering and physical route checks. No answer file imports.

Offsets and intervals refer to tokens in the actual, unpadded model prompt.
All intervals are half open. Question indices preserve the generator's order.
"""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import torch

SYSTEM = 'You are a helpful assistant.'
INTRO = 'Each person has one box. Each box has one code. Reply with just one digit.'
BOXES = {'letter': 'KMRT', 'number': '1234'}
FIELDS = {'id', 'parent', 'vocab', 'first', 'second', 'questions',
          'focus_rows', 'focus_questions'}
VISUAL = ('image', 'blank', 'full', 'image_askp', 'blank_askp')
VARIANTS = ('text', 'reword', 'askp', 'askv', 'explicit', 'unrelated', 'nondonor',
            'repeat', 'newdigits', 'indent', 'pad', 'bridge', *VISUAL)
BRIDGE = {
    'number': ('The record is in the file.\n', 'The entry is in the file.\n'),
    'letter': ('The record is on file.\n', 'The entry is on file.\n'),
}


def _check(ok, message):
    if not ok:
        raise ValueError('render16: ' + message)


def _digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def _swap(seq, pair):
    a, b = pair
    seq = list(seq)
    seq[a], seq[b] = seq[b], seq[a]
    return ''.join(seq)


def _fields(item):
    _check(set(item) == FIELDS, 'input-only schema required')
    p = re.findall(r'Box (.) belongs to (.)\.\n', item['first'])
    v = re.findall(r'Box (.) has code (.)\.\n', item['second'])
    _check(len(p) == len(v) == 4 and
           item['first'] == ''.join(f'Box {x} belongs to {y}.\n' for x, y in p) and
           item['second'] == ''.join(f'Box {x} has code {y}.\n' for x, y in v), 'table format')
    left, people = (''.join(a) for a in zip(*p))
    right, values = (''.join(a) for a in zip(*v))
    _check(sorted(left) == sorted(right) == sorted(BOXES[item['vocab']]) and
           len(set(people)) == 4 and re.fullmatch('[A-Z]{4}', people) and
           not set(people).intersection('KMRT') and sorted(values) == list('5678'),
           'physical row identities')
    names = sorted(people)
    focus = item['focus_rows']
    _check(len(focus) == 2 and 0 <= focus[0] < focus[1] < 4 and
           item['focus_questions'] == [names.index(people[i]) for i in focus] and
           item['questions'] == [f'What is the code of the box belonging to {x}?'
                                 for x in names], 'physical question route')
    return left, right, people, values


def _validate(items):
    _check(len(items) == len(set(i['id'] for i in items)) == 4, 'need four distinct cells')
    cells = [_fields(item) for item in items]
    left, right, people, values = cells[0]
    focus = items[0]['focus_rows']
    _check({left[i] for i in focus} == {right[i] for i in focus}, 'focus row symbols')
    for j, (item, cell) in enumerate(zip(items, cells)):
        _check(all(item[k] == items[0][k] for k in
                   ('parent', 'vocab', 'focus_rows', 'focus_questions', 'questions')),
               'mixed quartet')
        _check(cell == (_swap(left, focus) if j & 2 else left,
                        _swap(right, focus) if j & 1 else right,
                        people, values), 'incorrect physical swap graph')
    return cells


def route(items):
    """Order one quartet by the visible box sequences only. Mirror index is i ^ 2."""
    ordered = sorted(items, key=lambda i: _fields(i)[:2])
    _validate(ordered)
    return ordered


def _material(item, cell, variant):
    left, right, people, values = cell
    vocab = BOXES[item['vocab']]
    intro = INTRO
    questions = item['questions']
    candidates = '5678'
    controls = [i for i in range(4) if i not in item['focus_rows']]
    if variant == 'unrelated':
        people = 'abcd'
    if variant == 'nondonor':
        people = _swap(people, controls)
    if variant == 'repeat':
        # Fixed physical rows only. The prompt never identifies the changed value.
        vs = list(values)
        vs[controls[0]] = vs[item['focus_rows'][0]]
        values = ''.join(vs)
    if variant == 'newdigits':
        candidates = '0129'
        values = values.translate(str.maketrans('5678', candidates))
    if variant == 'explicit':
        intro += ' Choose from 5, 6, 7, 8.'
    p_fmt = 'Box {box} belongs to {name}.\n'
    v_fmt = 'Box {box} has code {code}.\n'
    if variant == 'reword':
        p_fmt = 'Box {box} is assigned to {name}.\n'
        v_fmt = 'The code in box {box} is {code}.\n'
        questions = [f'Which code does {e} receive?' for e in sorted(people)]
    p = ''.join(p_fmt.format(box=x, name=y) for x, y in zip(left, people))
    v = ''.join(v_fmt.format(box=x, code=y) for x, y in zip(right, values))
    if variant == 'bridge':
        p += ''.join(line*4 for line in BRIDGE[item['vocab']])
    if variant == 'indent':
        v = ''.join('  ' + line for line in v.splitlines(keepends=True))
    if variant == 'pad':
        intro = intro.replace(' Reply', ' - - - - Reply')
    if variant.endswith('askp'):
        candidates = vocab
        kind = 'letter' if item['vocab'] == 'letter' else 'digit'
        intro = f'Each person has one box. Reply with just one {kind}.'
        questions = [f'Which box belongs to {e}?' for e in sorted(people)]
        v = ''
    if variant == 'askv':
        intro = 'Each box has one code. Reply with just one digit.'
        questions = [f'What is the code of box {x}?' for x in vocab]
        p = ''
    return intro + '\n', p, v, questions, candidates, values


def _template(proc, model, message, trace=None):
    def chat(content, system=True):
        turns = [dict(role='system', content=SYSTEM)] if system else []
        turns.append(dict(role='user', content=content))
        return proc.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    mode = 'native_system'
    try:
        text = chat(message)
        _check(SYSTEM in text, 'system message lost')
    except Exception:
        if model != 'E':
            raise
        # Some Gemma chat templates require initial instructions in the first turn.
        mode = 'merged_first_turn'
        if isinstance(message, str):
            message = SYSTEM + '\n\n' + message
        else:
            message = [dict(message[0], text=SYSTEM + '\n\n' + message[0]['text']), *message[1:]]
        text = chat(message, False)
    _check(text.count(SYSTEM) == 1, 'system message')
    if trace is not None:
        trace['system'] = mode
    return text


def _boundary(offsets, pos):
    for i, (lo, hi) in enumerate(offsets):
        if hi > pos:
            _check(lo == pos, 'token crosses a mask boundary')
            return i
    raise ValueError('render16: missing mask boundary')


def _slot(offsets, pos):
    hits = [i for i, (lo, hi) in enumerate(offsets) if lo <= pos < hi]
    _check(len(hits) == 1, 'symbol needs a single token')
    return hits[0]


def _slots(offsets, start, table, pattern):
    return [_slot(offsets, start + m.start(1)) for m in re.finditer(pattern, table)]


def _layout(prompt, offsets, part, visual=None):
    intro, p, v, qs, _, _ = part
    if visual:
        intro = p = ''
    user = intro + p + v + qs[0]
    _check(prompt.count(user) == 1, 'chat template changed user text')
    p0 = prompt.index(user) + len(intro)
    v0 = p0 + len(p)
    q0 = v0 + len(v)
    lo, mid, end = [_boundary(offsets, pos) for pos in (p0, v0, q0)]
    pbox = _slots(offsets, p0, p, r'Box (.) ')
    pname = _slots(offsets, p0, p, r'to (.)\.')
    box = _slots(offsets, v0, v, r'[Bb]ox (.) ')
    code = _slots(offsets, v0, v, r'(\d)\.')
    for table, first, last, a, b in ((p, lo, mid, pbox, pname), (v, mid, end, box, code)):
        _check(len(a) == len(b) == (4 if table else 0) and
               all(first <= x < y < last for x, y in zip(a, b)), 'invalid slot coordinates')
    if visual:
        _check(0 < visual[0] < visual[1] < mid, 'visual tokens or end marker outside P')
        lo = visual[0] - 1  # include both image delimiters and all trailing separators
    layout = dict(p=(lo, mid), v=(mid, end), pbox=pbox, pname=pname, box=box, code=code)
    lines = p.splitlines(keepends=True)
    if len(lines) == 12:
        stops = [_boundary(offsets, p0 + len(''.join(lines[:i]))) for i in range(13)]
        _check(len(set(b-a for a, b in zip(stops, stops[1:]))) == 1,
               'bridge row width differs from P')
        layout.update(p=(lo, stops[4]), bridge=[(stops[4], stops[8]), (stops[8], mid)])
    return layout


def _candidate_ids(tok, prompt, tokens, candidates):
    # Check continuation at the real assistant boundary, including BOS and turn markers.
    answers = tok([prompt + d for d in candidates], add_special_tokens=False)['input_ids']
    _check(all(ids[:-1] == tokens for ids in answers), 'answer is not a one-token continuation')
    cand = [ids[-1] for ids in answers]
    _check(len(set(cand)) == 4 and all(tok.decode([k], clean_up_tokenization_spaces=False) == d
                                      for k, d in zip(cand, candidates)), 'candidate tokenizer round trip')
    return cand


def _assemble(items, model, variant, device, mats, ids, layout, cand, extra, image_sha=None):
    n = layout['v'][1]
    _check(len(ids) == 16 and len(set(map(len, ids))) == 1 and len(ids[0]) > n > 0,
           'question endpoints differ')
    prefixes = [seq[:n] for seq in ids[::4]]
    questions = [seq[n:] for seq in ids[:4]]
    _check(len(set(map(tuple, questions))) == 4 and
           all(seq == prefixes[j//4] + questions[j%4] for j, seq in enumerate(ids)),
           'question suffix or shared prefix changed')
    focus = items[0]['focus_rows']
    for i, pref in enumerate(prefixes):
        expected = [layout[key][r] for key, bit in (('pbox', 2), ('box', 1))
                    if i & bit and layout[key] for r in focus]
        _check([k for k, (a, b) in enumerate(zip(prefixes[0], pref)) if a != b] == expected,
               'non-target token changed in quartet')
    candidates = mats[0][4]
    indexes = ([[candidates.index(d) for d in p[5]] for p in mats]
               if not variant.endswith('askp') else [[]]*4)
    if layout['code']:
        for pref, ii in zip(prefixes, indexes):
            _check([pref[k] for k in layout['code']] == [cand[k] for k in ii],
                   'evidence digits do not match output token identities')
    hashes = [_digest([model, variant, i, pref, questions, cand,
                       None if image_sha is None else image_sha[j]])
              for j, (i, pref) in enumerate(zip(items, prefixes))]
    tensor = lambda x: torch.tensor(x, dtype=torch.long, device=device)
    return dict(prefix=tensor(prefixes), question=tensor([questions]*4), ids=tensor(indexes),
                cand=cand, candidate_text=list(candidates), extra=extra, input_sha=hashes,
                image_sha=image_sha, mirror=[2, 3, 0, 1], focus_rows=list(focus),
                focus_questions=list(items[0]['focus_questions']), **layout)


@lru_cache(maxsize=1)
def _font():
    from PIL import ImageFont
    try:
        face = ImageFont.truetype('DejaVuSansMono.ttf', 30)
    except OSError:
        from matplotlib import get_data_path
        face = ImageFont.truetype(str(Path(get_data_path()) / 'fonts/ttf/DejaVuSansMono.ttf'), 30)
    return face, hashlib.sha256(Path(face.path).read_bytes()).hexdigest()


def _page(lines, full, blank):
    from PIL import Image, ImageDraw
    font, _ = _font()
    rows = lines.splitlines()
    _check(len(rows) == (8 if full else 4), 'visual table row count')
    img = Image.new('RGB', (448, len(rows)*56), 'white')
    draw = ImageDraw.Draw(img)
    if not blank:
        for i, row in enumerate(rows):
            origin = (36, 38 + i*56)
            x0, y0, x1, y1 = draw.textbbox(origin, row, font=font, anchor='ls')
            _check(0 < x0 < x1 < img.width and i*56 < y0 < y1 < (i+1)*56, 'clipped text')
            draw.text(origin, row, fill='black', font=font, anchor='ls')
    return img


def _visual_message(intro, tail):
    return [dict(type='text', text=intro), dict(type='image'), dict(type='text', text=tail)]


def _image_batch(proc, model, prompts, pages):
    return proc(text=prompts, images=[[im] for im in pages] if model == 'E' else pages,
                add_special_tokens=False, padding=False, return_tensors='pt')


def _vision(proc, model, items, variant, device, mats):
    """One independent image per prefix. Use processor output to verify placeholder expansion."""
    tok = proc.tokenizer
    full = variant == 'full'
    blank = variant.startswith('blank')
    pages = [_page(p + (v if full else ''), full, blank) for _, p, v, *_ in mats]
    sha = [hashlib.sha256(im.tobytes()).hexdigest() for im in pages]
    expected = 1 if blank else 4 if full else 2
    _check(len(set(sha)) == expected and (full or sha[::2] == sha[1::2]), 'image pairing')
    if full:
        mats = [(intro, p, '', qs, candidates, values)
                for intro, p, _, qs, candidates, values in mats]
    prompts = [_template(proc, model, _visual_message(intro, v+q))
               for intro, _, v, qs, _, _ in mats for q in qs]
    _check(all(x.count(proc.image_token) == 1 and m[0].rstrip() in x
               for x, m in zip(prompts[::4], mats)), 'visual prompt layout')
    batch = _image_batch(proc, model, prompts[::4], pages)
    x = batch['input_ids']
    _check(x.shape[0] == 4 and bool(batch['attention_mask'].all()), 'image prompt padding')
    spots = x.eq(proc.image_token_id)
    loc = spots[0].nonzero(as_tuple=True)[0].tolist()
    _check(loc and loc == list(range(loc[0], loc[-1]+1)) and
           torch.equal(spots, spots[:1].expand_as(spots)), 'noncontiguous visual span')
    span = loc[0], loc[-1]+1
    marker = proc.image_token * len(loc)
    if model == 'E':
        marker = proc.boi_token + marker + proc.eoi_token
        _check(torch.equal(batch['mm_token_type_ids'].eq(1), spots), 'vision block mask')
        keys = ['image_position_ids', 'pixel_values', 'mm_token_type_ids']
        boi, eoi = proc.boi_token, proc.eoi_token
    else:
        keys = ['image_grid_thw', 'pixel_values']
        boi, eoi = '<|vision_start|>', '<|vision_end|>'
        _check(all(int(grid.prod()) == len(loc)*proc.image_processor.merge_size**2
                   for grid in batch['image_grid_thw']), 'vision grid')
    _check(int(x[0, span[0]-1]) == tok.convert_tokens_to_ids(boi) and
           int(x[0, span[1]]) == tok.convert_tokens_to_ids(eoi), 'vision delimiters')
    # All 16 native prompts must match the numerical processor path for each prefix.
    expanded = [t.replace(proc.image_token, marker) for t in prompts]
    enc = tok(expanded, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc['input_ids']
    _check(ids[::4] == x.tolist(), 'processor/tokenizer mismatch after image expansion')
    layouts = [_layout(expanded[4*j], enc['offset_mapping'][4*j], mat, span)
               for j, mat in enumerate(mats)]
    _check(all(l == layouts[0] for l in layouts), 'visual token coordinates differ')
    cand = _candidate_ids(tok, expanded[0], ids[0], mats[0][4])
    extra = {key: batch[key].to(device) for key in keys}
    if model == 'E':
        n = layouts[0]['v'][1]
        extra['mm_token_type_ids'] = extra['mm_token_type_ids'][:, :n].contiguous()
    out = _assemble(items, model, variant, device, mats, ids, layouts[0], cand, extra, sha)
    out.update(visual=span, font_sha=_font()[1], image_size=pages[0].size)
    return out


def render(proc, model, items, variant='text', device='cuda'):
    """Four physically paired cells. question includes the final prompt token."""
    _check(model in ('Q','E','L'), 'unknown model')
    _check(variant in VARIANTS, 'unknown variant')
    cells = _validate(items)
    mats = [_material(i, cell, variant) for i, cell in zip(items, cells)]
    if variant in VISUAL:
        return _vision(proc, model, items, variant, device, mats)
    tok = proc.tokenizer
    prompts = [_template(proc, model, intro + p + v + q)
               for intro, p, v, qs, _, _ in mats for q in qs]
    enc = tok(prompts, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc['input_ids']
    layouts = [_layout(prompts[4*j], enc['offset_mapping'][4*j], mat) for j, mat in enumerate(mats)]
    _check(all(l == layouts[0] for l in layouts), 'token coordinates differ')
    cand = _candidate_ids(tok, prompts[0], ids[0], mats[0][4])
    out = _assemble(items, model, variant, device, mats, ids, layouts[0], cand, {})
    if variant in ('indent', 'pad', 'unrelated', 'nondonor'):
        orig = _material(items[0], cells[0], 'text')
        base = _template(proc, model, ''.join(orig[:3]) + orig[3][0])
        b = tok([base], add_special_tokens=False, return_offsets_mapping=True)
        old = _layout(base, b['offset_mapping'][0], orig)
        delta = [i-j for i, j in zip(out['code'], old['code'])]
        shift = len(ids[0]) - len(b['input_ids'][0])
        if variant in ('indent', 'pad'):
            _check(shift == 4 and delta == ([1,2,3,4] if variant == 'indent' else [4]*4),
                   f'position control mismatch {variant} {shift} {delta}')
        else:
            _check(not shift and layouts[0] == old and
                   ids[0][old['v'][0]:] == b['input_ids'][0][old['v'][0]:],
                   'control changed visible token count, V or question')
        out.update(code_shift=delta, distance_shift=[shift-d for d in delta])
    return out


def freeze_cal(proc, model, cal_inputs, variants=VARIANTS):
    """Check template endpoints, answer tokens and native image paths on CAL only.

    Run one complete quartet per template and vocabulary. The render function
    verifies every quartet again, including the actual new entities at runtime.
    """
    rows = list(cal_inputs)
    _check(rows and all(re.fullmatch('cal_[0-9]{4}', i['parent']) for i in rows), 'not CAL')
    parent = min(i['parent'] for i in rows)
    result = dict(model=model, parent=parent, tokenizer=type(proc.tokenizer).__name__,
                  processor=type(proc).__name__, chat_sha=_digest(proc.chat_template),
                  templates={})
    for variant in variants:
        result['templates'][variant] = {}
        for vocab in BOXES:
            items = route([r for r in rows if r['parent'] == parent and r['vocab'] == vocab])
            out = render(proc, model, items, variant, 'cpu')
            f = {k: out[k] for k in ('p', 'v', 'code', 'box', 'pname', 'pbox', 'cand',
                                     'candidate_text', 'visual', 'font_sha', 'image_size',
                                     'image_sha', 'code_shift', 'distance_shift', 'bridge',
                                     'input_sha') if k in out}
            f['prefix_tokens'] = int(out['prefix'].shape[1])
            f['prompt_end'] = f['prefix_tokens'] + int(out['question'].shape[-1]) - 1
            intro, p, v, qs, _, _ = _material(items[0], _fields(items[0]), variant)
            if variant == 'bridge':
                f['bridge_fixed_lines'] = BRIDGE[vocab]
            expected = torch.cat((out['prefix'][0].expand(4, -1), out['question'][0]), 1)
            if variant in VISUAL:
                full = variant == 'full'
                page = _page(p + (v if full else ''), full, variant.startswith('blank'))
                turns = [_template(proc, model, _visual_message(intro, ('' if full else v) + q), f)
                         for q in qs]
                batch = _image_batch(proc, model, turns, [page]*4)
                _check(torch.equal(batch['input_ids'], expected), 'image paths differ across questions')
                for key, value in out['extra'].items():
                    x = batch[key]
                    if key == 'mm_token_type_ids':
                        x = x[:, :f['prefix_tokens']]
                    first = value.reshape(4, -1)[0]
                    _check(torch.equal(x.reshape(4, -1), first.expand(4, -1)),
                           'question-dependent image fields: ' + key)
                f['extra_shapes'] = {k: list(x.shape) for k, x in out['extra'].items()}
                f['image_invariance'] = True
            else:
                turns = [_template(proc, model, intro + p + v + q, f) for q in qs]
                batch = proc(text=turns, add_special_tokens=False, padding=False, return_tensors='pt')
                _check(torch.equal(batch['input_ids'], expected), 'text processor and tokenizer disagree')
            f['template_sha'] = _digest(turns)
            result['templates'][variant][vocab] = f
    for info, control in (('image', 'blank'), ('image_askp', 'blank_askp')):
        if {info, control} <= set(result['templates']):
            for vocab in BOXES:
                a, b = [result['templates'][v][vocab] for v in (info, control)]
                _check(all(a[k] == b[k] for k in a if k not in ('input_sha', 'image_sha')),
                       'blank control changed token layout')
    return result
