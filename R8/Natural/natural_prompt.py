"""Input-only VisDial formatter. No labels, ranking candidates, or task flags."""
from pathlib import Path
import json,hashlib
HERE=Path(__file__).resolve().parent
QSHA="eba72bb6e0c183c27f3e8daf8131e3600082464878268be7be19d8dd65434167"
ZIP_SHA="a9216ad315be425ebad833962cb0d87e8dfb246f6ec263d67d7a976087097700"
def check(condition,message):
    if not condition:raise ValueError(message)
def readrows():
    data=(HERE/"natural64.json").read_bytes()
    check(hashlib.sha256(data).hexdigest()==QSHA,"Question checksum")
    return json.loads(data)
def qtext(question):
    s=question.strip()
    return s if s.endswith("?") else s+"?"
def prompt(turn,mode="full"):
    """full and blind have identical text. For blind omit image, image wrapper and any retained image KV."""
    check(mode in ("full","blind","caption_only","history_only","question_only","questions_only"),"Unknown mode")
    text=[]
    if mode in ("full","blind","caption_only","questions_only"):
        text.append("Caption: "+turn["caption"])
    if mode in ("full","blind","history_only","questions_only"):
        for row in turn["history"]:
            text.append("Q: "+qtext(row["q"]))
            if mode!="questions_only":text.append("A: "+row["a"])
    text.extend(["Q: "+qtext(turn["q"]),"Answer with yes or no only."])
    return "\n".join(text)
if __name__=="__main__":
    turns=[r["qs"][0] for r in readrows()]
    for mode in ("full","blind","caption_only","history_only","question_only","questions_only"):
        from statistics import median
        test=[prompt(t,mode) for t in turns]
        n=[len(x.split())for x in test]
        print(mode,len(n),"word counts",min(n),median(n),max(n),"max characters",max(map(len,test)))

