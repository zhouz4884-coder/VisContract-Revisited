"""Local reference extraction after identity locking. Never include labels in a model input."""
import json
import pyarrow.parquet as pq
from prepare_r6chart import HERE,LOCK,ARCHIVE,QUESTIONS,inputs,check,digest,need,save,encode

def main():
    cfg,src,mirror=inputs()
    check(LOCK,"f1b0d7ae9e025b822d869029572f677aa3825818dc0fecbc00eb1c0223124a4c")
    check(ARCHIVE,"f0930cbe34d9ff3a8a2793483d44babb7d4aee1e572bc811814161e237e642ba")
    check(QUESTIONS,"468af404ba6c8cba7fa2e0bf30a24ed5e2a32628d37f3a347059434ab9297957")
    rows=json.loads(LOCK.read_bytes())["selection"]
    idx=[r["source_row"] for r in rows]
    a=pq.read_table(src,columns=["label"])["label"].take(idx).to_pylist()
    b=pq.read_table(mirror,columns=["label"])["label"].take(idx).to_pylist()
    need(len(a)==len(b)==len(rows)==96,"Missing rows")
    need(all(isinstance(y,str) and y.strip() and [y]==z for y,z in zip(a,b)),"Mirror disagreement")
    refs={record["qid"]:[y] for record,y in zip(rows,a)}
    need(len(refs)==96,"Missing references")
    path=HERE/"chart_test96.labels.json"
    save(path,encode(refs))
    print(path.name,len(refs),digest(path.read_bytes()))

if __name__=="__main__":main()

