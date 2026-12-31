"""Supplementary OCR for all 48 approved images. No answer strings used."""
from stage import *
SUPPL=H(file(HERE/'supplement.lock.json'))
def manifest():
    return H(jd([ocr_lock(),SUPPL,H(file(HERE/'bands.py'))]))
def path(j):
    check(type(j) is int and 0<=j<48)
    return PRIV/f'bands{j:02d}.dpapi'
def getband(j):
    import win32crypt
    _,b=win32crypt.CryptUnprotectData(file(path(j)),None,None,None,1)
    row=json.loads(b)
    check(row['lock']==manifest() and row['j']==j)
    return row
def crop(raw,reader,high):
    with Image.open(io.BytesIO(raw)) as im:
        im=ImageOps.exif_transpose(im).convert('L')
        width,height=im.size
        pieces=[]
        for i in range(3):
            top=max(0,int(height*(i-.08)/3));bot=min(height,int(height*(i+1.08)/3))
            image=im.crop((0,top,width,bot))
            if high:
                image=ImageOps.autocontrast(image,cutoff=1)
                image=image.point([max(0,min(255,int(1.45*(v-155)+155))) for v in range(256)])
            factor=(2610 if high else 2180)/max(image.size)
            image=image.resize((int(width*factor),int((bot-top)*factor)),Image.Resampling.BICUBIC)
            buf=io.BytesIO();image.convert('RGB').save(buf,format='PNG')
            reader.pipe.stdin.write(base64.b64encode(buf.getvalue())+b'\n');reader.pipe.stdin.flush()
            words=json.loads(base64.b64decode(reader.pipe.stdout.readline()))['words']
            for s,x,y,w,h in words:
                yc=(y+h/2)/factor+top
                if i<=yc/height*3<i+1:
                    pieces.append([s,x/factor,y/factor+top,w/factor,h/factor])
    return layout_dump(Layout(pieces))
def run():
    import win32crypt
    b,g,m,targets,q=bind()
    check(H(file(HERE/'paired.csv'))==json.loads(file(HERE/'supplement.lock.json'))['first_version'])
    reader=Reader()
    log('supplement_begin',version=manifest())
    try:
        for j,raw in images(g,m,targets):
            t=time.perf_counter()
            if not path(j).exists():
                pages=[crop(raw,reader,k) for k in (False,True)]
                payload=jd(dict(lock=manifest(),j=j,pages=pages))
                put(path(j),win32crypt.CryptProtectData(payload,'P1-supplement-local',None,None,None,1))
            row=getband(j)
            log('supplement',j=j,status='ok',sec=round(time.perf_counter()-t,3))
    finally:reader.close()
    log('supplement_done')
if __name__=='__main__':
    try:run()
    except Exception:failure('supplement');sys.exit(1)

