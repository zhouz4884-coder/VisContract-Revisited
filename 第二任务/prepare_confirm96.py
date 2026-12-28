"""Export only the 96 pre-registered TextVQA sources. No evaluation, sampling or answer access."""
import hashlib, importlib.util, io, json, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image
HERE=Path(__file__).resolve().parent
LOCK_SHA="e1978311fd5fad6eb5c3b7d50b1cfbeab85c06f05c782b902a33085b92ab06f9"
OUT=HERE/"textvqa_confirm96.zip"

def sha(x): return hashlib.sha256(x.encode() if isinstance(x,str) else x).hexdigest()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def module(name,digest):
    path=HERE/(name+".py")
    require(sha(path.read_bytes())==digest,"helper changed: "+name)
    spec=importlib.util.spec_from_file_location("_locked_confirm96_"+name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
def load_lock():
    raw=(HERE/'sources.lock.json').read_bytes()
    require(sha(raw)==LOCK_SHA,"wrong source lock")
    d=json.loads(raw)
    require(len(d["dev"])==48 and len(d["reserve"])==96,"split mismatch")
    both=d["dev"]+d["reserve"]
    for name in ("image","source"):
        require(len({x[name] for x in both})==144,"source overlap")
    require(len({q for x in both for q in x['questions']})==288 and all(len(x['questions'])==2 for x in both),"question overlap")
    return d

def export():
    if not __debug__: raise RuntimeError("Use Python without -O")
    fixed=load_lock()
    p=module("prepare","de32f44f150acf06053074ce8ddd4e805de600a3f0e5fef4e52ed696f0edab24")
    # Rebuild original exclusion and ranking solely for comparison to the existing lock.
    require(fixed==p.sources(),"original exclusions or order changed")
    require(sha((HERE/'textvqa_dev48.zip').read_bytes())=="a7390cef4c681cfeb0e6213834c3b2c25a7d4185fafc6d12c15049d6430caaa0","dev package changed")
    with zipfile.ZipFile(HERE/'textvqa_dev48.zip') as f:
        legacy=json.loads(f.read("index.json"))
    require([x["sha"] for x in legacy]==[x['image'] for x in fixed["dev"]],"dev image mismatch")
    require([sha(q['id']) for x in legacy for q in x['qs']]==[q for x in fixed['dev'] for q in x['questions']],"dev question mismatch")
    selected=fixed['reserve']
    qset={q for x in selected for q in x['questions']}
    qrows={}
    for line in p.INPUTS.open(encoding='utf8'):
        key=sha(p.field(line,"id"))
        if key in qset:
            require(key not in qrows,"duplicate registry ID")
            qrows[key]=json.loads(line)
    require(set(qrows)==qset,"incomplete input identity")
    index=[]
    images={f.stem:f for f in (p.TD/"textvqa_standard5000/images").iterdir() if f.is_file()}
    table=Counter()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_STORED) as z:
        for n,x in enumerate(selected):
            image=images[x["image"]].read_bytes()
            require(sha(image)==x['image'],"image mismatch")
            with Image.open(io.BytesIO(image)) as im:
                size=im.size
                table[im.format]+=1
                im.load()
            qs=[]
            for q in x['questions']:
                r=qrows[q]
                require(r["original_image_sha256"]==x["image"] and sha(r["source_cluster_id"])==x["source"],"source mismatch")
                require((r["width"],r["height"])==size and r["image_bytes"]==len(image),"raw image changed")
                require(sha(r["question"])==r["question_sha256"] and sha(r["id"])==q,"question mismatch")
                qs.append({"id":r["id"],"q":r["question"]})
            require(qs[0]['q']!=qs[1]['q'],"same question")
            index.append({"id":str(n),"sha":x['image'],"qs":qs})
            z.writestr(zipfile.ZipInfo(f"{n}.jpg"),image)
        z.writestr(zipfile.ZipInfo("index.json"),p.enc(index))
    with zipfile.ZipFile(buf) as z:
        require(z.testzip() is None and len(z.infolist())==97,"invalid archive")
        require(all(f.compress_type==zipfile.ZIP_STORED for f in z.infolist()),"unexpected compression")
        require(json.loads(z.read("index.json"))==index,"index changed")
        require(all(sha(z.read(x["id"]+".jpg"))==x["sha"] for x in index),"archive image content changed")
    p.save(OUT.name,buf.getvalue())
    print("PASS",fixed['counts'],table,OUT.stat().st_size,sha(OUT.read_bytes()))
if __name__=="__main__":export()
