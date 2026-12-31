"""Controlled Windows scoring environment only, offline. No dataset discovery."""
import sys,os,hashlib,json,io,time,traceback,datetime,zipfile,csv
from pathlib import Path
from field_rules import *
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
D=ROOT/'R12/F01'
Z=ROOT/'R13/F01'
PRIV=HERE/'private'
DESIGN='28b6a9fef4b740568fe9b749b1344cc15752c5304ec2a4114f3bcb573a680d81'
LOCK='e75714c71a44d06e9a9fb3aaf32768c34606a37c1eb061bfd013bbf5a8b37494'
def H(x):
    return hashlib.sha256(x).hexdigest()
def jd(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def check(x):
    if not x:raise ValueError('integrity')
def strict(x):
    check(x.is_relative_to(ROOT) and x.resolve(strict=True)==x and x.is_file() and not x.is_symlink())
    return x
def file(x,sha=None):
    b=strict(x).read_bytes()
    if sha:check(H(b)==sha)
    return b
def put(p,b):
    check(p.is_relative_to(HERE) and p.resolve()==p)
    if p.exists():check(file(p)==b)
    else:
        tmp=p.with_name(f'.{p.name}.{os.getpid()}.tmp')
        with tmp.open('xb') as f:
            f.write(b);f.flush();os.fsync(f.fileno())
        tmp.rename(p)
    return H(b)
def emit(p,data):
    check(len(data)>0)
    s=io.StringIO(newline='')
    out=csv.DictWriter(s,fieldnames=list(data[0]),lineterminator='\n')
    out.writeheader();out.writerows(data)
    return put(p,s.getvalue().encode())
def log(kind,**kw):
    PRIV.mkdir(exist_ok=True)
    check(PRIV.resolve()==PRIV)
    d=dict(stage=kind,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw)
    with (PRIV/'journal.ndjson').open('ab') as f:f.write(jd(d)+b'\n')
    print(jd(d).decode(),flush=True)
def failure(kind):
    ex=sys.exc_info()[1]
    log(kind,status='failed',exception=type(ex).__name__,frames=[(Path(f.filename).name,f.lineno) for f in traceback.extract_tb(ex.__traceback__)])
def bind():
    check(__debug__ and sys.flags.dont_write_bytecode)
    protocol=json.loads(file(HERE/'p1.lock.json',LOCK))
    b=protocol['binding']
    if (HERE.parent/'design.lock.json').is_file():file(HERE.parent/'design.lock.json',DESIGN)
    file(ROOT/'R14/supplement/R14-Pilot/Goal.md',b['goal'])
    for k in ('metric12','guard12'):file(D/(k+'.py'),b[k])
    sys.path.insert(0,str(D))
    import metric12 as m, guard12 as guard
    check(Path(m.__file__)==D/'metric12.py' and Path(guard.__file__)==D/'guard12.py')
    allow,q,off=m.permit(b['p0'],'P0')
    check(allow==guard.W and guard.W_HASH==b['allow'])
    targets=m.plan(allow,q,off)
    for j in range(48):
        w=guard.legal('B',j,False)
        check(w==allow['dev'][j] and len(w['qids'])==2)
    check(all(len({w[k] for w in allow['dev']})==48 for k in ('src','parent')))
    return b,guard,m,targets,[[s['q'] for s in x['questions']] for x in q]
def docs(m):
    import pyarrow.parquet as pq
    return pq.ParquetFile(strict(ROOT/'R7/Doc_new/train-00003-of-00012.parquet'))
def images(guard,m,targets):
    seen=set()
    # One authorized question per page suffices to fetch the page pixels.
    pos={k:v for k,v in targets.items() if v[1]==0}
    check(len(pos)==48)
    with docs(m) as p:
        for k,r in m.read_rows()(p,pos,['image','questionId','question','ucsf_document_id']):
            j,turn,qid,q,parent=pos[k];b=r['image']['bytes']
            check(j not in seen and turn==0 and r['question']==q and 'r8doc:'+str(r['questionId'])==qid)
            check(H(r['ucsf_document_id'].encode())==parent and H(b)==guard.legal('B',j,False)['src'])
            seen.add(j)
            yield j,b
    check(len(seen)==48)

def ocr_lock():
    return H(jd([DESIGN,LOCK,*[H(file(HERE/k)) for k in ('field_rules.py','stage.py','win_ocr.ps1')]]))
def boxfile(j):
    check(type(j) is int and 0<=j<48)
    return PRIV/('p%02d.ocr.dpapi'%j)
def savebox(j,obj):
    import win32crypt
    buf=jd(dict(obj,j=j,locked=ocr_lock()))
    cipher=win32crypt.CryptProtectData(buf,'P1-local',None,None,None,1)
    return put(boxfile(j),cipher)
def loadbox(j):
    import win32crypt
    key,data=win32crypt.CryptUnprotectData(file(boxfile(j)),None,None,None,1)
    obj=json.loads(data)
    check(obj['j']==j and obj['locked']==ocr_lock())
    return obj
def layout_dump(x):
    return dict(n=x.n,H=x.H,lines=x.lines,quality=x.quality)
def layout(obj):
    x=Layout([]);vars(x).update(obj);return x
def strata():
    b,guard,m,targets,q=bind()
    log('field_begin',locked=ocr_lock(),phase='pre-label')
    reader=Reader()
    try:
        for j,raw in images(guard,m,targets):
            start=time.perf_counter()
            if not boxfile(j).exists():
                a=reader(raw)
                z=reader(raw,True)
                savebox(j,dict(layouts=[layout_dump(a),layout_dump(z)],engine=reader.language))
            att=loadbox(j)
            log('ocr',j=j,sec=round(time.perf_counter()-start,3),status='ok',input=H(jd([LOCK,j,DESIGN])),output=H(file(boxfile(j))))
    finally:reader.close()
    out=[]
    for j in range(48):
        p=loadbox(j)
        for t in range(2):
            f,g=[layout(rec).extract(q[j][t]) for rec in p['layouts']]
            out.append(dict(j=j,turn=t+1,layer=f['layer'],secondary=g['layer'],quality=int(p['layouts'][0]['quality']),pair_count=min(99,len(f['pairs']))))
    sha=emit(HERE/'strata.csv',out)
    put(HERE/'strata.seal.json',jd(dict(phase='before_predictions_and_references',design=DESIGN,lock=LOCK,code=ocr_lock(),n=96,sha=sha,engine=p['engine'])))
    log('field_sealed',n=len(out),sha=sha)
if __name__=='__main__':
    try:strata()
    except Exception:
        failure('stratification');sys.exit(1)

