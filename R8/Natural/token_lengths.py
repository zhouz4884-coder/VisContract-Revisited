"""Optional verification of text-only lengths against public tokenizer JSONs. No image or dialogue is transmitted."""
from natural_prompt import readrows,prompt,check
from collections import Counter
from statistics import median
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import requests
from tokenizers import Tokenizer
SPEC=[
    ("gemma-3n-E2B-it","e76efbd6e2805dc67539cb9db475f9b25af72187","c4c19736bf24d1c6805cf49340e31bd02c70fb7857a2cb31065c90c2b5719c4e"),
    ("gemma-4-E2B-it","8d46078a6a7635da2771a051ca04d8df6d390454","ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2"),
    ("gemma-4-E4B-it","7be97628b8d5b94ab7bf249ef6ede14d17defd5c","91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc")]
def run(spec):
    name,rev,h=spec
    session=requests.Session()
    session.trust_env=False
    try:
        url="https://www.modelscope.cn/models/google/"+name+"/resolve/"+rev+"/tokenizer.json"
        response=session.get(url,timeout=(10,60))
        check(response.status_code==200,"Public tokenizer unavailable")
        check(sha256(response.content).hexdigest()==h,"Tokenizer checksum")
        t=Tokenizer.from_str(response.content.decode("utf-8"))
        out={}
        for m in ("full","caption_only","question_only"):
            sizes=[len(t.encode(prompt(r["qs"][0],m),add_special_tokens=False).ids) for r in readrows()]
            out[m]=[min(sizes),median(sizes),max(sizes)]
        return name,out
    except requests.RequestException as e:
        return name,type(e).__name__
if __name__=="__main__":
    for item in ThreadPoolExecutor(3).map(run,SPEC):print(item)

