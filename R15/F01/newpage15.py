"""Image-only prefix and one ROT K1/V2 archive for manifest-bound development pages.

Only build() consumes a new page. The caller checks the frozen manifest digest.
No historical dataset, answers or directory discovery. Keep the native vision tower.
"""
from pathlib import Path
import hashlib
import io
import json
import os
import random
import re

import numpy as np
from PIL import Image
import torch

Z=Path(__file__).resolve().parent
_READY=Z/'private'/'ready'
_COUNT=96
_MODULES={
    'engine4':'eadf76c90b1e15d0854937a072b1cb266277b49567e7947ba2e4017d7d6dbdfd',
    'dialog_io':'43a4bf80ab4e75d5b42a6892d67fb57699dba1ab5d1c3d2c07e89605e19797ed',
    'qq10':'c0d6ae1c4b7e3b1f74ab88aed2c252788f51c3fa65c06e7908cf5ef4bb639940',
}

def _check(cond,why):
    if not cond:
        raise ValueError('R15 new prefix: '+why)

def _hash(data):
    return hashlib.sha256(data).hexdigest()

def _module(mod):
    _check(_hash(Path(mod.__file__).read_bytes())==_MODULES[mod.__name__], 'incompatible visual implementation')

def _validate_rule(m):
    if m.tag=='Q':
        expected=list(range(28))
        width=[2048]*28
        glob=expected
    elif m.tag=='E':
        glob=[5,11,17,23]
        expected=list(range(24))+([22]*5+[23])*3
        width=[4096 if i in glob else 2048 for i in range(24)]
    else:
        raise ValueError('R15 new prefix: invalid model')
    r=m.rule
    _check(r['owner']==expected and r['price']==width and r['sources']['global']==glob, 'owner or width mismatch')
    _check(len(m.lm.layers)==r['n']==len(expected), 'number of reader layers')
    _check(hasattr(m.net.model,'vision_tower' if m.tag=='E' else 'visual'), 'vision tower missing')

def load_model(tag):
    """Use the exact R11 engine without sys12.setup's archive-only tower removal."""
    if tag not in ('E','Q') or not __debug__:
        raise ValueError('R15 new prefix: invalid model or optimizations')
    _check(torch.cuda.device_count()==1 and torch.cuda.get_device_name().endswith('RTX 3090'), 'single-card binding')
    torch.set_num_threads(1)
    random.seed(6123012)
    torch.manual_seed(6123012)
    np.random.seed(6123012)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if tag=='Q':
        import qq10
        _module(qq10)
        m=qq10.load()
    else:
        import engine4, dialog_io
        _module(engine4);_module(dialog_io)
        m=engine4.Model(tag)
    _check(m.tag==tag, 'model binding')
    _validate_rule(m)
    return m

def _entry(manifest,j):
    _check(type(j) is int and 0<=j<_COUNT,'sample outside approved range')
    _check(type(manifest) is dict and type(manifest.get('rows')) is list and len(manifest['rows'])==_COUNT,
           'manifest shape')
    row=manifest['rows'][j]
    _check(type(row) is dict and set(row)=={'j','sha','packet','source','size'},'manifest fields')
    _check(type(row['j']) is int and row['j']==j,'manifest position')
    for key in ('sha','packet','source'):
        _check(isinstance(row[key],str) and bool(re.fullmatch('[0-9a-f]{64}',row[key])), 'invalid digest')
    _check(type(row['size']) is list and len(row['size'])==2 and all(type(x) is int and x>0 for x in row['size']),
           'manifest dimensions')
    return row

def _read(root,j,ext,sha):
    _check(ext in ('png','json') and type(j) is int and 0<=j<_COUNT,'invalid packet request')
    f=root/f'i{j:03d}.{ext}'
    _check(f.is_absolute() and f.resolve(strict=True)==f and f.is_file() and not f.is_symlink(),'redirected input')
    data=f.read_bytes()
    _check(_hash(data)==sha,'packet identity mismatch')
    return data

def _image(row,root):
    data=_read(root,row['j'],'png',row['sha'])
    with Image.open(io.BytesIO(data),formats=['PNG']) as image:
        _check(image.format=='PNG' and list(image.size)==row['size'] and getattr(image,'n_frames',1)==1,
               'image identity mismatch')
        return image.convert('RGB')

def _questions(row,root):
    data=_read(root,row['j'],'json',row['packet'])
    packet=json.loads(data.decode('utf-8'))
    _check(type(packet) is dict and set(packet)=={'j','sha','questions'},'unexpected packet fields')
    _check(type(packet['j']) is int and packet['j']==row['j'] and packet['sha']==row['sha'],'foreign questions')
    q=packet['questions']
    _check(type(q) is list and len(q)==2 and all(type(x) is str and x.strip() for x in q),'invalid questions')
    return q

def _capture(m,image,sha):
    if m.tag=='Q':
        import qq10
        p=qq10.capture(m,image,sha)
        p.is_cal=False
        return p,None
    import base10
    # The fixed blank visual message used by R8 visual.capture. Do not bind any question yet.
    sample=dict(image=image,source=sha,style='doc',prompt='')
    blank,idx,end=m.prepare(sample)
    a=m.capture(sample)
    a.check()
    _check(a.end==end and torch.equal(idx,a.idx),'inconsistent visual grid')
    _check(torch.equal(idx,torch.arange(end-a.n,end,device=idx.device)),'noncontiguous visual span')
    p=base10.Page()
    p.model=m;p.src=sha;p.s=end-a.n;p.N=p.n=int(a.n);p.end=p.start=end;p.delta=0
    p.full=a.blocks[:len(m.rule['price'])]
    _check(a.start==end and p.s>0 and p.N>0,'logical position mismatch')
    return p,blank

def _encode(p):
    import pack12, codec10
    _check(len(p.full)==len(p.model.rule['price']) and p.start==p.s+p.N,'prefix size mismatch')
    layout=[[1,2] for _ in p.full]
    sh=codec10.Shelf(p,'rot')
    raw,cost=sh.encode(layout,'LS')
    info=dict(sha=_hash(raw),bytes=len(raw),by_source=cost,header=len(raw)-sum(cost),layout=layout,mode='LS')
    pack=pack12.Pack(raw,info,p,'rot')
    decoded=pack.blocks()
    expected=sh.layout(layout,'LS')
    _check(len(decoded)==len(expected)==len(p.full),'physical source coverage')
    _check(all(torch.equal(a,b) for pair,reference in zip(decoded,expected) for a,b in zip(pair,reference)),
           'native decoder mismatch')
    # Caller may apply any frozen calibration to this same file. No other file is encoded.
    pack.memo.clear()
    return pack

def _bind(p,image,blank,q):
    # Never attach a teacher reply or use gold answers. The second turn uses the current arm.
    m=p.model
    p.qs=[{'q':question} for question in q]
    if m.tag=='Q':
        import qq10
        _,first=qq10.bind(p,image,q[0])
        p._first=first
        # Validate the native template without revealing or consulting an actual answer.
        _,next_ids=qq10.bind(p,image,q[0],'94617',q[1])
        _check(next_ids==p.seq(1,'94617'),'Qwen second-turn format mismatch')
        for attr in ('pixels','pos','ids','grid','visual_idx'):
            delattr(p,attr)
    else:
        import dialog_io
        f,end=dialog_io.native(m,image,q[0])
        _check(end==p.start and torch.equal(blank['input_ids'][:,:end],f['input_ids'][:,:end]),'question-dependent prefix')
        for k in ('pixel_values','image_position_ids'):
            if k in f:_check(torch.equal(f[k],blank[k]),'question-dependent pixels')
        first=f['input_ids'][0,end:].tolist()
        p.sep=dialog_io.check(m,image,first,q[0],q[1])
        _check(len(p.sep) in (1,2),'invalid separator')
        p._first=dialog_io.suffix(m,p.sep,q[0])
        _check(first==p._first and p.start+len(first)+24<m.rule['window'],'Gemma suffix mismatch')
        p.seq(1,'94617')
    _check(p.seq(0)==first and len(first)>0,'first-turn format mismatch')

@torch.no_grad()
def build(m,j,manifest):
    """Capture the blank image once, encode one K1/V2 archive, only then open prompt bytes."""
    _check(__debug__,'optimized interpreter')
    row=_entry(manifest,j)
    _validate_rule(m)
    image=_image(row,_READY)
    try:
        p,blank=_capture(m,image,row['sha'])
        pack=_encode(p)
        q=_questions(row,_READY)
        p.idx=j;p.j=j
        _bind(p,image,blank,q)
    finally:
        image.close()
    return p,pack
