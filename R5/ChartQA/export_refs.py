"""Offline-only reference export after the sample lock and inference ZIP are frozen."""
from prepare import require, LOCK, ARCHIVE, digest, encoded, save
from fetch import OFF_DATA, DATA, HERE, checked, OFF_SIZE, OFF_SHA
import json
import pyarrow.parquet as pq

def main():
    require(checked() and checked(OFF_DATA,OFF_SIZE,OFF_SHA),"Verify Parquet digests")
    require(digest(LOCK.read_bytes())=="35166c55a39eb348589ac0fbb622fd7d7f2080fcf97a13a6079df96a37bb5d97",
            "Sample lock missing or changed")
    require(digest(ARCHIVE.read_bytes())=="6f588d6cfe9978a13a52ca5b8691a4de6122b31957b4d6aeed58c5c2881d408d",
            "Inference ZIP missing or changed")
    rows=json.loads(LOCK.read_bytes())["selection"]
    a=pq.read_table(OFF_DATA,columns=["label"])["label"].to_pylist()
    b=pq.read_table(DATA,columns=["label"])["label"].to_pylist()
    require(len(a)==len(b)==1920,"Split mismatch")
    require(all([v]==w for v,w in zip(a,b)),"Mirrored references do not agree")
    answers={r["qid"]:[a[r["source_row"]]] for r in rows}
    require(len(answers)==128 and all(isinstance(y[0],str) and y[0].strip() for y in answers.values()),"Malformed label")
    path=HERE/"chartqa_val128.labels.json"
    save(path,encoded(answers))
    print(len(answers),digest(path.read_bytes()))

if __name__=="__main__":main()

