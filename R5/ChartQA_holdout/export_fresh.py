"""Local reference extraction after identity locking. Never include labels in a model input."""
import json
import pyarrow.parquet as pq
from prepare_fresh import HERE,LOCK,ARCHIVE,QUESTIONS,inputs,check,digest,need,save,encode

def main():
    cfg,src,mirror=inputs()
    check(LOCK,"8e93a7c3003f25e2b19033abbf25aad165f661ffa64bd4338d2fce5d6c12f8b6")
    check(ARCHIVE,"7ea2e1f48775cbe35ae5158ef9104121f8af850649b639f05fba6b6785362b78")
    check(QUESTIONS,"84075d25f359c9480ddb52c06b705bfe374977789ce368cf80766f89c684dde9")
    rows=json.loads(LOCK.read_bytes())["selection"]
    idx=[r["source_row"] for r in rows]
    a=pq.read_table(src,columns=["label"])["label"].take(idx).to_pylist()
    b=pq.read_table(mirror,columns=["label"])["label"].take(idx).to_pylist()
    need(len(a)==len(b)==len(rows)==192,"Missing rows")
    need(all(isinstance(y,str) and y.strip() and [y]==z for y,z in zip(a,b)),"Mirror disagreement")
    refs={record["qid"]:[y] for record,y in zip(rows,a)}
    need(len(refs)==192,"Missing references")
    path=HERE/"chart_fresh192.labels.json"
    save(path,encode(refs))
    print(path.name,len(refs),digest(path.read_bytes()))

if __name__=="__main__":main()

