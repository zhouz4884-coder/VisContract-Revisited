"""Offline, score-blind TextVQA source lock and dev-only export."""
import csv,hashlib,io,json,re,zipfile
from pathlib import Path
from collections import defaultdict,Counter
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REG=ROOT/"baseline_matrix_v3/configs/datasets/v3"
TD=ROOT/"TrajKV/data"
INPUTS=REG/"textvqa_full_inputs.jsonl"
P2=REG/"textvqa_p2_inputs.jsonl"
LOCK=ROOT/"新课题_20261227/evidence/sources.tsv"
OLD=ROOT/"benchmark_samples/textvqa_samples.jsonl"
SALT="viscontract-research-20261227/textvqa/v1"
REV="9c0699cd19768ac5ab97568f6b3cbac4c0062884"
def sha(s):
    return hashlib.sha256(s.encode() if isinstance(s,str) else s).hexdigest()
def field(line,name):
    m=re.search(r'"'+re.escape(name)+r'"\s*:\s*"([A-Za-z0-9:_-]+)"',line)
    if not m:raise ValueError("missing metadata "+name)
    return m.group(1)
def save(name,b):
    p=HERE/name
    if p.exists():
        if p.read_bytes()!=b:raise ValueError("refusing to change "+name)
    else:
        with p.open("xb") as f:f.write(b)
def enc(d):return (json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n').encode()
def sources():
    g=defaultdict(list)
    # Do not deserialize any questions while determining membership.
    for l in INPUTS.open(encoding="utf-8"):
        s=field(l,'source_cluster_id')
        assert s=="textvqa:image:"+field(l,"source_id") and field(l,"dataset_revision")==REV
        g[s].append((field(l,"original_image_sha256"),field(l,"id"),field(l,"question_sha256")))
    assert len(g)==3166 and sum(map(len,g.values()))==5000
    assert all(len(set(r[0] for r in v))==1 for v in g.values())
    assert len({v[0][0] for v in g.values()})==len(g)
    pool={s for s,v in g.items() if len(v)==2 and len({x[2] for x in v})==2}
    assert len(pool)==1834
    old={"textvqa:image:"+field(l,"image_id") for l in OLD.open(encoding="utf-8")}
    assert len(old)==641 and old<=g.keys()
    reg={x["source"]:x["image"] for x in csv.DictReader(LOCK.open(encoding='utf-8-sig'),delimiter='\t') if x["domain"]=="textvqa"}
    assert len(reg)==250 and {sha(s):v[0][0] for s,v in g.items() if sha(s) in reg}==reg
    p2={field(l,'source_cluster_id') for l in P2.open(encoding='utf-8')}
    assert len(p2)==500 and set(sorted(g,key=lambda k:sha("20261119\0textvqa\0"+k))[:500])==p2
    for item in ['p93_textvqa_grouped_input_fixed/textvqa_image_manifest.jsonl',
                 'p93_textvqa_grouped_input/textvqa_samples.jsonl','p93_textvqa_grouped_input_fixed/textvqa_samples.jsonl']:
        path=ROOT/'VisContract_P14_2/results'/item
        assert old=={"textvqa:image:"+field(l,"image_id") for l in path.open(encoding="utf8")}
    filters=[("VisContract_legacy1000",old),("other_all250",{s for s in g if sha(s) in reg}),("fixed500",p2)]
    for d in ["round5_text64","round6_text256","textvqa_future256"]:
        hashes={f.stem for f in (TD/d/"images").iterdir() if f.is_file()}
        filters.append((d,{s for s,v in g.items() if v[0][0] in hashes}))
        assert len(filters[-1][1])==len(hashes)
    counts={'eligible':len(pool)}
    for n,items in filters:
        pool-=items
        counts["after_"+n]=len(pool)
    assert len(pool)>=144
    r=[]
    for s in sorted(pool,key=lambda s:sha(SALT+"/source/"+s))[:144]:
        vs=sorted(g[s],key=lambda x:sha(SALT+"/order/"+x[1]))
        r.append(dict(source=sha(s),image=vs[0][0],questions=[sha(x[1]) for x in vs]))
    assert len({x['image'] for x in r})==144
    record=dict(revision=REV,seed=SALT,counts=counts,dev=r[:48],reserve=r[48:],file_sha256={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in [INPUTS,P2,LOCK,OLD]})
    save("sources.lock.json",enc(record))
    return record
def export_dev(record):
    selected=record['dev']
    take={q for r in selected for q in r["questions"]}
    qrows={}
    for l in INPUTS.open(encoding='utf8'):
        q=sha(field(l,"id"))
        if q in take:qrows[q]=json.loads(l)
    idx=[]
    images={f.stem:f for f in (TD/"textvqa_standard5000/images").iterdir()}
    buf=io.BytesIO()
    formats=Counter()
    with zipfile.ZipFile(buf,"w",compression=zipfile.ZIP_STORED) as z:
        for i,a in enumerate(selected):
            k=a["image"]
            raw=images[k].read_bytes()
            assert sha(raw)==k
            with Image.open(io.BytesIO(raw)) as im:
                size=im.size
                formats[im.format]+=1
                im.load()
            qs=[]
            for q in a["questions"]:
                x=qrows[q]
                assert (x["width"],x["height"])==size and sha(x["question"])==x["question_sha256"]
                assert x["original_image_sha256"]==k and sha(x["source_cluster_id"])==a["source"]
                qs.append({"id":x["id"],"q":x["question"]})
            assert len(qs)==2 and qs[0]['q']!=qs[1]['q']
            idx.append({"id":str(i),"sha":k,"qs":qs})
            z.writestr(zipfile.ZipInfo(str(i)+".jpg"),raw)
        z.writestr(zipfile.ZipInfo("index.json"),enc(idx))
    with zipfile.ZipFile(buf) as z:
        assert len(z.infolist())==49 and all(x.compress_type==0 for x in z.infolist()) and z.testzip() is None
        assert json.loads(z.read('index.json'))==idx and len({q['id'] for x in idx for q in x['qs']})==96
        assert all(sha(z.read(x["id"]+".jpg"))==x["sha"] for x in idx)
    save("textvqa_dev48.zip",buf.getvalue())
    print(record["counts"],formats,len(buf.getvalue()),sha(buf.getvalue()))
if __name__=="__main__":
    if not __debug__: raise RuntimeError("Run without -O to enforce source checks.")
    export_dev(sources())
