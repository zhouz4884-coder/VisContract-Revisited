"""CPU-only DocVQA split. Reads no answers. Selection is completed before question extraction."""
import argparse,collections,hashlib,io,json,re,zipfile
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
TD=ROOT/"TrajKV/data"
SHARDS=TD/"docvqa_round7_train_pinned"
LEG=ROOT/"VisContract_P14_2/results"
R18=ROOT/"baseline_matrix_v3/data/round18_doc_source_audit_v1"
R7=ROOT/"TrajKV/audit/a2/round7_doc_confirm128_candidate_pool_v1.json"
REG=ROOT/"baseline_matrix_v3/configs/datasets/v3/docvqa_locators.jsonl"
SEED="viscontract/docnew/20261227/v1"
REV="539088ef8a8ada01ac8e2e6d4e372586748a265e"
LOCK=HERE/"docnew.lock.json"
LOCK_SHA="9ecefe1230df58ef8a6426bc0233575a46ab6885e65afcd4c1ff0f47372a0da9"
def H(s):return hashlib.sha256(s.encode() if isinstance(s,str) else s).hexdigest()
def ck(ok,n):
    if not ok:raise ValueError(n)
def enc(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def save(path,raw):
    if path.exists():ck(path.read_bytes()==raw,"refusing overwrite: "+path.name)
    else:
        with path.open('xb') as f:f.write(raw)
def info(path):
    j=json.loads(path.read_bytes())
    return j
def shards():
    a=info(R7)
    ck(a['revision']==REV and a['original_split']=='train','bad shard metadata')
    paths=[]
    for entry in sorted(a['shard_identities'],key=lambda v:v['path']):
        p=SHARDS/Path(entry['path']).name
        ck(H(p.read_bytes())==entry['sha256'] and p.stat().st_size==entry['bytes'],'shard differs')
        paths.append(p)
    ck(len(paths)==2,"wrong split")
    return paths
def selected_rows(file,indices,cols):
    f=pq.ParquetFile(file)
    pos=0
    for i in range(f.num_row_groups):
        size=f.metadata.row_group(i).num_rows
        chosen=sorted(x-pos for x in indices if pos<=x<pos+size)
        if chosen:
            table=f.read_row_group(i,columns=cols).take(chosen)
            for order,row in zip(chosen,table.to_pylist()):yield pos+order,row
        pos+=size
def dhash(im):
    pix=list(im.convert('L').resize((9,8)).tobytes())
    return sum(int(pix[9*j+i]>pix[9*j+i+1])<<(8*j+i) for j in range(8) for i in range(8))
def inventory():
    paths=shards()
    docs=collections.defaultdict(list)
    total=set()
    for idx,p in enumerate(paths):
        a=pq.ParquetFile(p).read(columns=['questionId','ucsf_document_id','ucsf_document_page_no','docId','data_split']).to_pylist()
        for i,r in enumerate(a):
            q=str(r['questionId'])
            ck(r['data_split']=='train' and q not in total and q.isdigit(),'row identity')
            total.add(q)
            docs[r['ucsf_document_id']].append((idx,i,q,r['docId'],r['ucsf_document_page_no']))
    ck(len(total)==6578 and len(docs)==1135,"bad source counts")
    # Exactly two records in the full two-shard parent union, and both on one page.
    candidates={d:rr for d,rr in docs.items() if len(rr)==2 and len({x[3:] for x in rr})==1}
    counts=dict(rows=len(total),parents=len(docs),exact_pair=len(candidates))
    valid=set()
    for f in sorted((TD/'docvqa_validation_pinned').glob('*.parquet')):
        valid.update(pq.ParquetFile(f).read(columns=['ucsf_document_id']).column(0).to_pylist())
    ck(len(valid)==938,"bad validation guard")
    p179=[x.decode() for f in (LEG/'p179_data/api').glob('*.json') for x in re.findall(rb'"ucsf_document_id"\s*:\s*"([A-Za-z0-9_]+)"',f.read_bytes())]
    ck((len(p179),len(set(p179)))==(4000,661),'incomplete P179 source IDs')
    h=info(R7)
    spec=info(R18/"DOC_CANDIDATE_SOURCE_AUDIT_SPEC_v1.json")
    ck(spec["question_or_answer_values_projected"] is False,"not a metadata-only projection")
    priors=set()
    guards={}
    for p in sorted(R18.glob("*parent*jsonl")):
        # These are pre-existing parent-only exclusion projections, not reserved inputs.
        raw=p.read_bytes()
        if 'reserve' in p.name:ck(H(raw)=="695b37f0e4a0e7cc5c861f87402c9ad188b04b793f6b902200fdce4215ecb08c","unexpected projection")
        guards[p.name]=H(raw)
        for line in raw.splitlines():
            x=json.loads(line)
            ck(set(x)<={'dataset','source_cluster_id','source_id','original_image_sha256'},'guard content')
            if x["dataset"]=="docvqa":priors.add(x["source_cluster_id"].removeprefix("docvqa:ucsf:"))
    ck(len(guards)==11,"expected 11 prior identity sets")
    for name,previous in [('validation',valid),('p179_all',set(p179)),('round18_guards',priors),('round7_confirm',{x['source_document_id'] for x in h['candidates128']})]:
        candidates={d:v for d,v in candidates.items() if d not in previous}
        counts["after_"+name]=len(candidates)
    protected={int(v) for v in info(LEG/"p179_data/exclusion_hashes.json")}
    ck(len(protected)==280,'insufficient legacy hash inventory')
    imguard={f.stem for p in TD.iterdir() if p.is_dir() and (p.name.startswith('docvqa_') or p.name=='round8_doc_train64') for f in (p/'images').glob('*') if f.is_file()}
    imguard.update(json.loads(x)["image_sha256"] for x in REG.open(encoding='utf8'))
    images={}
    for idx,p in enumerate(paths):
        target={i:d for d,v in candidates.items() for j,i,*_ in v if j==idx}
        for i,r in selected_rows(p,target,['image']):
            d=target[i];b=r['image']['bytes'];k=H(b)
            with Image.open(io.BytesIO(b)) as im:
                wh=list(im.size)
                digest=dhash(im)
                rgb=H(im.convert('RGB').tobytes())
                fmt=im.format
            fingerprint=dict(image=k,wh=wh,rgb=rgb,format=fmt,dhash64=digest,nbytes=len(b))
            ck(images.setdefault(d,fingerprint)==fingerprint,"same page different pixels")
    ck(set(images)==set(candidates),"missing candidate image")
    counts['legacy_dhash_count']=len(protected)
    for name,good in [('exact',lambda x:x['image'] not in imguard),
                      ('p166_dhash',lambda x:all((x['dhash64']^h).bit_count()>2 for h in protected))]:
        candidates={d:v for d,v in candidates.items() if good(images[d])}
        counts['after_'+name]=len(candidates)
    duplicate={d for d in candidates for e in candidates if d!=e and (images[d]['rgb']==images[e]['rgb'] or (images[d]['dhash64']^images[e]['dhash64']).bit_count()<=2)}
    candidates={d:v for d,v in candidates.items() if d not in duplicate}
    counts['after_near_both']=len(candidates)
    print(counts)
    print('resolution',[(side,sum(min(images[d]['wh'])>=side for d in candidates)) for side in [500,600,640,700,768,800,900,960,1024]])
    print('area',[(area,sum(images[d]['wh'][0]*images[d]['wh'][1]>=area for d in candidates)) for area in [401408,800000,1000000,1250000,1600000,2000000]])
    return candidates,images,counts,guards
def freeze():
    candidates,images,counts,guards=inventory()
    order=sorted((d for d in candidates if min(images[d]['wh'])>=1024 and images[d]['wh'][0]*images[d]['wh'][1]>=2000000),
                 key=lambda d:H(SEED+'/parent/'+d))
    ck(len(order)>=104,"too few eligible documents")
    locked=[]
    for d in order[:104]:
        rows=sorted(candidates[d],key=lambda r:H(SEED+'/order/'+r[2]))
        locked.append(dict(parent=H(d),page=H(d+'/'+str(rows[0][4])),**images[d],
                           rows=[dict(file=x[0],offset=x[1],id='docnew:'+x[2]) for x in rows]))
    record=dict(revision=REV,shards=info(R7)['shard_identities'],seed=SEED,counts=counts,
                identity_sha256=guards,dev32=locked[:32],confirm72=locked[32:])
    raw=enc(record)
    ck(H(raw)==LOCK_SHA,"recomputed source lock changed")
    save(LOCK,raw)
    print("lock",H(raw))
    return record
def load_lock():
    ck(LOCK.is_file() and H(LOCK.read_bytes())==LOCK_SHA,"source lock differs")
    d=info(LOCK)
    ck(d['revision']==REV and d['seed']==SEED and d['shards']==info(R7)['shard_identities'],'wrong manifest')
    rows=d['dev32']+d['confirm72']
    ck(len(d['dev32'])==32 and len(d['confirm72'])==72,'split size')
    ck(all(len({x[k] for x in rows})==104 for k in ('parent','image','page','rgb')),'overlap')
    ck(len({q['id'] for x in rows for q in x['rows']})==208,'overlap questions')
    return d
def projection(items,cols):
    out={}
    for n,path in enumerate(shards()):
        targets={v['offset']:(v,x) for x in items for v in x['rows'] if v['file']==n}
        for i,r in selected_rows(path,targets,['questionId','ucsf_document_id','ucsf_document_page_no']+cols):
            v,x=targets[i];src=r['ucsf_document_id']
            ck(H(src)==x['parent'] and H(src+'/'+str(r['ucsf_document_page_no']))==x['page'],'wrong page')
            ck('docnew:'+str(r['questionId'])==v['id'] and v['id'] not in out,'wrong question id')
            out[v['id']]=r
    ck(len(out)==2*len(items),'missing questions')
    return out
def export(split):
    items=load_lock()[split]
    rows=projection(items,['image','question'])
    buf=io.BytesIO()
    index=[]
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_STORED) as z:
        for i,x in enumerate(items):
            qs=[]
            for q in x['rows']:
                r=rows[q['id']]
                raw=r['image']['bytes']
                ck(H(raw)==x['image'] and len(raw)==x['nbytes'],'image changed')
                ck(isinstance(r['question'],str) and r['question'].strip(),'empty question')
                qs.append(dict(id=q['id'],q=r['question']))
            ck(len({' '.join(q['q'].casefold().split()) for q in qs})==2,'duplicate questions')
            z.writestr(zipfile.ZipInfo(str(i)+'.jpg'),raw)
            index.append(dict(id=str(i),sha=x['image'],qs=qs))
        z.writestr(zipfile.ZipInfo('index.json'),enc(index))
    with zipfile.ZipFile(buf) as z:
        ck(z.testzip() is None and json.loads(z.read('index.json'))==index,'bad ZIP')
        ck(len(z.infolist())==len(index)+1 and all(x.compress_type==0 for x in z.infolist()),'archive members')
        for p in index:
            raw=z.read(p['id']+'.jpg')
            ck(H(raw)==p['sha'],'image SHA')
            with Image.open(io.BytesIO(raw)) as im:im.verify()
    save(HERE/('docnew_'+split+'.zip'),buf.getvalue())
    print(split,len(index),collections.Counter(x['format'] for x in items),len(buf.getvalue()),H(buf.getvalue()))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--freeze',action='store_true')
    p.add_argument('--export',choices=['dev32','confirm72','both'])
    a=p.parse_args()
    if a.freeze:freeze()
    if a.export:
        for split in (['dev32','confirm72'] if a.export=='both' else [a.export]):export(split)
    if not a.freeze and not a.export:inventory()
