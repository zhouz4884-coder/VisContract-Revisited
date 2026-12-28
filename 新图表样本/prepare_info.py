"""Offline, label-free InfographicVQA validation data selection and ZIP export."""
import collections,csv,hashlib,io,json,re,zipfile
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TD=ROOT/"TrajKV/data"
REG=ROOT/"baseline_matrix_v3/configs/datasets/v3"
REV="539088ef8a8ada01ac8e2e6d4e372586748a265e"
SEED="viscontract/infovqa/dev48/20261227/v1"
EXCL=ROOT/"新课题_20261227/evidence/sources.tsv"
LOCK=HERE/"info_dev48.lock.json"
OUT=HERE/"info_dev48.zip"
FILES={
  'full_inputs':'0dc74bec6d1ef1e3b577265be648a8d415d7ece7cf606cebc6fe3754106534fc',
  'locators':'b59e8100c035a3b66185268838599f3212f19f37e9925657ac4b596e5f317557',
  'p2_inputs':'353dba9f703dce8269e3653fe54106518e7b564a809bb8ced501643a78970969',
  'p1_inputs':'2fe80c3e00c12e6570023acf2899d2c3847d7ffe16ee8bf9b34acaa082a11fe0'}
def H(v):return hashlib.sha256(v.encode() if isinstance(v,str) else v).hexdigest()
def ck(b,msg):
    if not b:raise ValueError(msg)
def meta(s,k):
    m=re.search(rb'"'+k.encode()+rb'"\s*:\s*"([^"]+)"',s)
    ck(m is not None,k)
    return m.group(1).decode()
def encoded(d):return (json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def save(path,data):
    if path.exists():ck(path.read_bytes()==data,"refusing to change "+path.name)
    else:
        with path.open('xb') as f:f.write(data)
def load(p):return json.loads(p.read_bytes())
def lines(tag):
    raw=(REG/("infovqa_"+tag+".jsonl")).read_bytes()
    ck(H(raw)==FILES[tag],"registry changed "+tag)
    return raw.splitlines()
def source_files():
    m=load(ROOT/'TrajKV/audit/a2/round8_infovqa_official_metadata_v1.json')
    ck(m['revision']==REV and len(m['files'])==4,'unexpected release')
    files={}
    for x in m["files"]:
        p=TD/"infovqa_validation_round8_pinned"/Path(x['path']).name
        ck(p.stat().st_size==x['bytes'] and H(p.read_bytes())==x['sha256'],'input checksum')
        files[x['sha256']]=p
    return files
def select():
    g=collections.defaultdict(list)
    for line in lines('full_inputs'):
        # Extract only metadata, never answer or question text, for selection.
        s=meta(line,'source_cluster_id');qid=meta(line,'id')
        ck(qid=='infovqa:validation:'+meta(line,'question_id') and meta(line,'dataset_revision')==REV,'split or ID mismatch')
        g[s].append((qid,meta(line,"question_sha256"),meta(line,'original_image_sha256')))
    ck((len(g),sum(map(len,g.values())))==(500,2801),'wrong registry')
    ck(all(len({v[2] for v in seq})==1 for seq in g.values()) and len({a[0][2] for a in g.values()})==500,"unexpected image mapping")
    p1={meta(line,'source_cluster_id') for line in lines('p1_inputs')}
    p2={meta(line,'source_cluster_id'):meta(line,'id') for line in lines('p2_inputs')}
    ck(len(p1)==128 and set(p2)==set(g),"fixed panel mismatch")
    excl={r['source']:r['image'] for r in csv.DictReader(EXCL.open(encoding="utf-8-sig"),delimiter='\t') if r["domain"]=="infovqa"}
    ck(len(excl)==196 and {H(k):v[0][2] for k,v in g.items() if H(k) in excl}==excl,'program guard mismatch')
    r8={p.stem for p in (TD/"round8_infovqa_val64/images").iterdir() if p.is_file()}
    ck(len(r8)==64 and r8<={v[0][2] for v in g.values()},"round8 guard")
    dev=load(HERE.parent/'第二任务/sources.lock.json')
    doc=load(HERE.parent/'新文档样本/docnew.lock.json')
    local={x['image'] for x in dev['dev']+dev['reserve']+doc['dev32']+doc['confirm72']}
    pool={k for k,v in g.items() if len({x[1] for x in v})>=2}
    counts={'available':len(pool)}
    for label,guard in [('prior196',set(excl.values())),('r8_64',r8),('p1_128',{g[k][0][2] for k in p1}),('current_text_doc',local)]:
        pool={k for k in pool if g[k][0][2] not in guard}
        counts['after_'+label]=len(pool)
    candidates={}
    for k in pool:
        qs=sorted((v for v in g[k] if v[0]!=p2[k]),key=lambda v:H(SEED+'/q/'+v[0]))
        unique={}
        for v in qs:unique.setdefault(v[1],v)
        if len(unique)>=2:candidates[k]=list(unique.values())[:2]
    counts['after_excluding_every_p2_id']=len(candidates)
    ck(len(candidates)>=48,'not enough eligible sources')
    selected=[]
    for k in sorted(candidates,key=lambda k:H(SEED+'/source/'+k))[:48]:
        qs=candidates[k]
        selected.append(dict(source=H(k),image=qs[0][2],questions=[dict(id="info:"+q[0].rsplit(':',1)[1],sha=q[1]) for q in qs]))
    ck(len({q['id'] for p in selected for q in p['questions']})==96,'qid collision')
    rec=dict(seed=SEED,revision=REV,registry=FILES,exclusion_metadata=H(EXCL.read_bytes()),counts=counts,dev=selected)
    save(LOCK,encoded(rec))
    return rec

def export():
    locked=select()
    pages=locked['dev']
    qmap={q['id'].split(':')[-1]:(p,q) for p in pages for q in p['questions']}
    files=source_files()
    loc=collections.defaultdict(dict)
    for row in map(json.loads,lines('locators')):
        qid=row['id'].rsplit(':',1)[1]
        if qid not in qmap:continue
        ck(row['image_sha256']==qmap[qid][0]['image'] and row['source_sha256'] in files,'wrong locator')
        loc[row['source_sha256']][row['row_in_file']]=qid
    images={};input_text={};sizes=[];fmts=collections.Counter()
    for tag,look in loc.items():
        pf=pq.ParquetFile(files[tag]);start=0
        for n in range(pf.num_row_groups):
            size=pf.metadata.row_group(n).num_rows
            take=sorted(k-start for k in look if start<=k<start+size)
            if take:
                selected=pf.read_row_group(n,columns=['questionId','question','image','data_split']).take(take)
                for j,r in zip(take,selected.to_pylist()):
                    qid=look[start+j]; page,expected=qmap[qid]
                    ck(str(r['questionId'])==qid and r['data_split']=='val' and H(r['question'])==expected['sha'],'wrong question or split')
                    b=r['image']['bytes'];h=H(b)
                    ck(h==page['image'] and images.setdefault(h,b)==b,'wrong image')
                    input_text[expected['id']]=r['question']
            start+=size
    ck(len(images)==48 and len(input_text)==96,"incomplete selection")
    index=[];buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_STORED) as z:
        for i,p in enumerate(pages):
            b=images[p['image']]
            with Image.open(io.BytesIO(b)) as im:
                im.load();fmts[im.format]+=1;sizes.append(im.width*im.height)
            qs=[dict(id=q['id'],q=input_text[q['id']]) for q in p['questions']]
            ck(len({' '.join(q['q'].casefold().split()) for q in qs})==2,'non-distinct queries')
            index.append(dict(id=str(i),sha=p['image'],qs=qs))
            z.writestr(zipfile.ZipInfo(f"{i}.jpg"),b)
        z.writestr(zipfile.ZipInfo('index.json'),encoded(index))
    with zipfile.ZipFile(buf) as z:
        ck(z.testzip() is None and all(x.compress_type==0 for x in z.infolist()) and len(z.infolist())==49,'ZIP verification failed')
        ck(json.loads(z.read("index.json"))==index and all(H(z.read(x['id']+'.jpg'))==x['sha'] for x in index),'index verification failed')
    save(OUT,buf.getvalue())
    print('PASS',locked['counts'],fmts,'pixels',min(sizes),sum(sorted(sizes)[23:25])/2,max(sizes))
    print('lock',H(LOCK.read_bytes()),'zip',OUT.stat().st_size,H(OUT.read_bytes()))
if __name__=="__main__":export()
