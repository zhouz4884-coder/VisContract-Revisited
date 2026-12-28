"""Fetch one public DocVQA parquet using fixed ranges; never transmit project data."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,requests,time

HERE=Path(__file__).resolve().parent
FILE="train-00003-of-00012.parquet"
REV="539088ef8a8ada01ac8e2e6d4e372586748a265e"
PATH=HERE/FILE
URL=f"https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/resolve/{REV}/DocVQA/{FILE}"
SIZE=327482106
SHA="9f05b9bb30aa9467178d7505757cd7582d07cb44d421e31556f8d27334642e42"
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()
def block(bounds):
    a,b=bounds
    for n in range(5):
        try:
            with requests.get(URL,headers={"Range":f"bytes={a}-{b}","Accept-Encoding":"identity"},stream=True,timeout=(15,65)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f"bytes {a}-{b}/{SIZE}":
                    raise ValueError(f'unexpected range status {r.status_code}')
                data=r.content
                if len(data)==b-a+1:return a,data
        except (requests.RequestException,ValueError):pass
        time.sleep(1+n)
    raise RuntimeError(f'public byte range {a}-{b} unavailable')
def load():
    if PATH.exists():
        if PATH.stat().st_size!=SIZE or digest(PATH)!=SHA:raise ValueError("existing source not recognized")
        return PATH
    step=4*1024*1024
    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks=list(pool.map(block,[(a,min(a+step,SIZE)-1) for a in range(0,SIZE,step)]))
    h=hashlib.sha256()
    for _,data in blocks:h.update(data)
    if h.hexdigest()!=SHA or sum(len(d) for _,d in blocks)!=SIZE:raise ValueError("download identity mismatch")
    with PATH.open("xb") as f:
        for a,data in blocks:
            if f.tell()!=a:raise ValueError("invalid ordering")
            f.write(data)
    if digest(PATH)!=SHA:raise ValueError("on-disk verify")
    return PATH
if __name__=="__main__":
    path=load();print(path.name,path.stat().st_size,digest(path))
