"""TAT-DQA author train release. An input-format amendment only, before inference.
The selected pages, sequence, questions and references remain unchanged.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import binascii, hashlib, io, json, os, struct, zlib
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image
import build_new15 as m

H=m.sha;J=m.jd;check=m.chk;write=m.write
ROOT=m.WORK
HERE=m.HERE
PRIORM='bceb302ff4e66359e288a456052413b59833475e3286b14a36a569ac1bf4f005'
PRIORL='a328051fcf0de552e7d02f9e86566b3f112de7b55819b33dff695c50e40295b3'
DPI=144


def load(f,h):
    check(f.resolve()==f,'source path')
    x=f.read_bytes();check(H(x)==h,'signature')
    return json.loads(x)


def take(row):
    uid=row['uid']
    filename='train/'+uid+'.pdf'
    entry=files[filename]
    f=ROOT/'train_pdf'/(uid+'.pdf')
    check(f.resolve()==f,'pdf path')
    info,past=entry
    if f.exists():
        b=f.read_bytes()
    else:
        start=info[-1]
        raw=m.fetch(m.DOCS,start,past-1)
        hdr=struct.unpack_from('<4s5H3I2H',raw)
        check(hdr[0]==b'PK\x03\x04' and hdr[2:4]==(0,8) and hdr[6:9]==info[7:10],'pdf header')
        check(raw[30:30+hdr[9]].decode()==filename,'pdf identity')
        offset=30+hdr[9]+hdr[10]
        check(offset+info[8]==len(raw),'pdf stream')
        b=zlib.decompress(raw[offset:],-15)
    check(len(b)==info[9] and binascii.crc32(b)==info[7] and b.startswith(b'%PDF'),'pdf integrity')
    write(f,b)
    return f


def render(row,pdf):
    j=row['j'];tag=f'i{j:03d}'
    with pymupdf.open(pdf) as d:
        check(len(d)==1 and not d.needs_pass,'not a single-page report')
        page=d[0]
        pix=page.get_pixmap(dpi=DPI,colorspace=pymupdf.csRGB,alpha=False,annots=True)
        b=pix.tobytes('png')
        size=[pix.width,pix.height]
        img=Image.frombytes('RGB',size,pix.samples)
        chars=len(page.get_text('text'))
        rawhash=H(J(size)+pix.samples)
    prev=(ROOT/'ready'/(tag+'.png')).read_bytes()
    check(H(prev)==row['sha'],'wrong prior PNG')
    original=Image.open(io.BytesIO(prev)).convert('L')
    # Page identity check only. Do not filter on similarity or scores.
    downsized=img.convert('L').resize(original.size,Image.Resampling.LANCZOS)
    def vec(im):
        return np.asarray(im.resize((56,56),Image.Resampling.BOX),dtype=float).ravel()
    corr=float(np.corrcoef(vec(original),vec(downsized))[0,1])
    old=load(ROOT/'ready'/(tag+'.json'),row['packet'])
    check(old['j']==j and old['sha']==row['sha'],'prior input')
    sha=write(ROOT/'ready_hd'/(tag+'.png'),b)
    p=dict(j=j,sha=sha,questions=old['questions'])
    packet=write(ROOT/'ready_hd'/(tag+'.json'),J(p)+b'\n')
    result=dict(j=j,sha=sha,packet=packet,source=row['source'],size=size)
    quality=dict(j=j,n_chars=chars,page_count=1,thumbnail_correlation=corr,
                 pdf_sha=H(pdf.read_bytes()),image_sha=sha,pixel_sha=rawhash,bytes=len(b))
    return result,dict(row,sha=sha,packet=packet),quality


def main():
    global files
    prior=load(HERE/'new15_manifest.json',PRIORM)
    load(HERE/'new15.lock.json',PRIORL)
    gold=load(ROOT/'gold.json',prior['gold'])
    check(len(gold)==96 and prior['n']==96 and prior['lock']==PRIORL,'n')
    lock=dict(version='r15-tatdqa-train-hd-v1',previous_lock=PRIORL,previous_manifest=PRIORM,
          source='TAT-DQA author train release, same 96 source reports, same ordered questions and answer references',
          revision=m.REV,policy='Original author PNG files are all 224x224 thumbnails. Render the exact matched single-page PDF using PyMuPDF at 144 DPI, RGB, no alpha. No cropping, no redraw, no resampling by score. Verify originating UID, member CRC, one page, same ordered text, unique sources and RGB values.',
          renderer=pymupdf.VersionBind,dpi=DPI,script=H(Path(__file__).read_bytes()),n=96)
    h=write(HERE/'new15_hd.lock.json',J(lock)+b'\n')
    print('render lock',h,flush=True)
    files=m.read_index()
    for j,(a,q) in enumerate(zip(gold,prior['rows'],strict=True)):
        check(a['j']==j and all(a[z]==q[z] for z in ('j','sha','packet','source')),'pair mismatch')
    with ThreadPoolExecutor(max_workers=6) as pool:
        pdfs=list(pool.map(take,gold))
    print('pdf members ready',len(pdfs),flush=True)
    samples=[];labels=[];summary=[]
    for j,(a,pdf) in enumerate(zip(gold,pdfs,strict=True)):
        r,g,v=render(a,pdf);samples.append(r);labels.append(g);summary.append(v)
        if (j+1)%16==0:print('rendered',j+1,flush=True)
    check(len({s['source']for s in samples})==len({s['pixel_sha']for s in summary})==96,'duplicate report')
    hg=write(ROOT/'gold_hd.json',J(labels)+b'\n')
    ha=write(HERE/'new15_hd.audit.json',J(summary)+b'\n')
    new=dict(version='r15-tatdqa-train-hd-v1',lock=h,rows=samples,gold=hg,n=96,issuer_year=2019,
            audit=ha,scope='TAT-DQA train single-page extraction, private PDF rendering at 144 DPI; pre-inference format amendment')
    hp=write(HERE/'new15_hd_manifest.json',J(new)+b'\n')
    print('HD ready',hp,flush=True)
    print('dimensions',np.min([s['size']for s in samples],axis=0),np.max([s['size']for s in samples],axis=0))
    print('chars',np.percentile([s['n_chars'] for s in summary],[0,10,50,100]))
    print('corr',np.percentile([s['thumbnail_correlation']for s in summary],[0,10,50,100]))
    print('bytes',sum(s['bytes']for s in summary))


if __name__=='__main__':
    main()
