from pathlib import Path
from hashlib import sha256
from urllib.parse import urlsplit
import requests
HERE=Path(__file__).resolve().parent
REV="b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
FNAME="val-00000-of-00001-0f11003c77497969.parquet"
URL=f"https://huggingface.co/datasets/HuggingFaceM4/ChartQA/resolve/{REV}/data/{FNAME}"
SHA="de58d649aaac8343e6a3fa5ab362a0458d5b5374f4112a95fea5d1d9253dd86e"
SIZE=50225558
DATA=HERE/FNAME
OFF_REV="af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
OFF_DATA=HERE/"val-00000-of-00001.parquet"
OFF_URL=f"https://huggingface.co/datasets/ahmed-masry/ChartQA/resolve/{OFF_REV}/data/{OFF_DATA.name}"
OFF_SHA="46ee830d03a1f288ef21be3d8d149d307cbf09404f9e056906169e617679fb09"
OFF_SIZE=50238778

def checked(DATA=DATA,SIZE=SIZE,SHA=SHA):
    return DATA.is_file() and DATA.stat().st_size==SIZE and sha256(DATA.read_bytes()).hexdigest()==SHA

def fetch(DATA=DATA,SIZE=SIZE,SHA=SHA,URL=URL):
    if DATA.exists():
        if not checked(DATA,SIZE,SHA): raise ValueError("Mismatched existing file")
        return
    s=requests.Session()
    s.trust_env=False
    try:
        data=bytearray()
        with s.get(URL,timeout=(15,80),stream=True) as r:
            if r.status_code!=200:
                raise ValueError(f"{r.status_code} from {urlsplit(r.url).hostname}")
            for buf in r.iter_content(128*1024):
                data.extend(buf)
                if len(data)>SIZE: raise ValueError("size exceeded")
    except requests.RequestException as e:
        raise RuntimeError(type(e).__name__) from None
    if len(data)!=SIZE or sha256(data).hexdigest()!=SHA: raise ValueError("Bad download")
    with DATA.open("xb") as f:f.write(data)

if __name__=="__main__":
    fetch()
    print(DATA.name,SIZE,SHA)
    fetch(OFF_DATA,OFF_SIZE,OFF_SHA,OFF_URL)
    print(OFF_DATA.name,OFF_SIZE,OFF_SHA)

