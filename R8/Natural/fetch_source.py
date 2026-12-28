from pathlib import Path
import hashlib,json,requests,sys
HERE=Path(__file__).resolve().parent
P182=HERE.parents[2]/"VisContract_P14_2"/"results"/"p182_dataset_audit"/"visdial"
EXPECTED={"dialogs.zip":"28b4d63521adb6bb2fa190cd0ecd256df56eaf14c61262349cb249f5a0e1756f","images.zip":"bc0a5a0483fca19d5394ba5f1b280678ae32dbc1842692f2593b2b8d2467cae1","dense.json":"7ccedf0aa7e6620cfff499137fb1c4f4ef53f6d6d8ede0847dbdcc0edf297a5b"}
SIZE={"dialogs.zip":5905232,"images.zip":331430399,"dense.json":1145338}
SRC=HERE/"source_local"
def digest(v):return hashlib.sha256(v).hexdigest()
def check(ok,msg):
    if not ok:raise ValueError(msg)
def confirmed(name):
    p=SRC/name
    if not p.is_file():return False
    with p.open("rb") as stream:check(p.stat().st_size==SIZE[name] and hashlib.file_digest(stream,"sha256").hexdigest()==EXPECTED[name],"Changed source "+name)
    return True
def fetch(name):
    SRC.mkdir(exist_ok=True)
    if confirmed(name):return
    meta=json.loads((P182/"manifest.json").read_bytes())
    check(meta["sha256"][name]==EXPECTED[name],"Incorrect manifest")
    if name=="dense.json":
        raw=(P182/name).read_bytes()
        check(digest(raw)==EXPECTED[name],"Invalid dense references")
        with (SRC/name).open("xb") as f:f.write(raw)
    else:
        url=meta["urls"][name]
        check(url.startswith("https://www.dropbox.com/scl/fi/"),"Unexpected endpoint")
        tmp=SRC/(name+".part")
        for retry in range(4):
            offset=tmp.stat().st_size if tmp.exists() else 0
            if offset==SIZE[name]:break
            check(0<=offset<SIZE[name],"Bad partial")
            session=requests.Session()
            session.trust_env=False
            headers={"Accept-Encoding":"identity"}
            if offset:headers["Range"]=f"bytes={offset}-"
            try:
                with session.get(url,headers=headers,stream=True,timeout=(10,60)) as r:
                    print(name,r.status_code,offset,flush=True)
                    check(r.status_code==(206 if offset else 200),"Not a valid public download")
                    if offset:check(r.headers.get("Content-Range","").startswith(f"bytes {offset}-"),"Wrong offset")
                    with tmp.open("ab" if offset else "xb") as f:
                        for block in r.iter_content(256*1024):
                            offset+=len(block)
                            check(offset<=SIZE[name],"Unexpected size")
                            f.write(block)
            except requests.RequestException as e:print(type(e).__name__,flush=True)
        with tmp.open("rb") as stream:check(hashlib.file_digest(stream,"sha256").hexdigest()==EXPECTED[name],"Source mismatch")
        tmp.rename(SRC/name)
    check(confirmed(name),"Incomplete")
if __name__=="__main__":
    for k in ("dense.json","dialogs.zip","images.zip"):
        fetch(k)
        print(k,SIZE[k],EXPECTED[k],flush=True)

