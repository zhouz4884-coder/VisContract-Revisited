"""Continue Doc_holdout in its unchanged candidate order, with frozen rejection rules. No model outputs or references."""
from pathlib import Path
from collections import defaultdict,Counter
import io,json,hashlib,re,struct,zipfile,statistics
import pyarrow.parquet as pq
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ORIGINAL=HERE.parent/'Doc_holdout'
OLDLOCK=ORIGINAL/'doc_fresh96.lock.json'
PRIOR_SHA='930a47ca59966466d8377e7f7f6ea5deeebfe6fa9459b6f93dbf6fa220ed6fd3'
REV='539088ef8a8ada01ac8e2e6d4e372586748a265e'
PATH=ORIGINAL/'train-00010-of-00012.parquet'
SHA='66ce2781f362621ca0bf32e55ba39a384708c76331b31aaee67a3bae19c5927d'
SIZE=309937202
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def H(x):return hashlib.sha256(x.encode() if isinstance(x,str) else x).hexdigest()
def enc(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()
def save(name,b):
    if Path(name).name!=name:raise ValueError("output must be local")
    p=HERE/name
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('refusing to change '+name)
    else:
        with p.open('xb') as f:f.write(b)
SEED="VisContract/R5/doc_fresh96/v1/20261228"
TD=ROOT/'TrajKV/data'
R4=ROOT/'VisContract_再研究/新文档样本/docnew.lock.json'
V=ROOT/'VisContract_P14_2/results'
R18=ROOT/'baseline_matrix_v3/data/round18_doc_source_audit_v1'
LOC=ROOT/'baseline_matrix_v3/configs/datasets/v3/docvqa_locators.jsonl'
LOCK=HERE/'doc_phase96.lock.json'
OUT=HERE/'doc_phase96.zip'
QUEST=HERE/'doc_phase96.json'
def ck(v,msg):
    if not v:raise ValueError(msg)
def source():
    ck(PATH.stat().st_size==SIZE and digest(PATH)==SHA,'wrong parquet release')
    return pq.ParquetFile(PATH)
def dhash(im):
    z=im.convert("L").resize((9,8)).tobytes()
    return sum(int(z[9*j+i]>z[9*j+i+1])<<(8*j+i) for j in range(8) for i in range(8))
def read_rows(pf,chosen,cols):
    # Parquet decompression is by row group, Python objects only for selected rows.
    start=0
    for j in range(pf.num_row_groups):
        end=start+pf.metadata.row_group(j).num_rows
        off=sorted(k-start for k in chosen if start<=k<end)
        if off:
            table=pf.read_row_group(j,columns=cols).take(off)
            for i,r in zip(off,table.to_pylist()):yield start+i,r
        start=end
def make_guards():
    ck(digest(OLDLOCK)==PRIOR_SHA,"old lock changed")
    ck(digest(ORIGINAL/'old_doc_parent.json')=='89e941b2779bbcfc8ca317d5164d59d8551264d0ec36a73f1bc466891bcb4d93',"parent metadata changed")
    ck(digest(ORIGINAL/'prepare_freshdoc.py')=='59459bf5bc977e6fc75d4e2c36a7160dede6308f751083d4e4a8aec82495fc50',"selector code changed")
    prev=json.loads((ORIGINAL/'old_doc_parent.json').read_bytes())
    r4=json.loads(R4.read_bytes())
    ck(digest(R4)=='9ecefe1230df58ef8a6426bc0233575a46ab6885e65afcd4c1ff0f47372a0da9','R4 panel changed')
    guards={};checks={}
    for name,subdir,n in [('validation','docvqa_validation_pinned',938),('old_train_1_2','docvqa_round7_train_pinned',1135)]:
        parents={H(str(s))for f in (TD/subdir).glob("*.parquet")for s in pq.ParquetFile(f).read(columns=['ucsf_document_id']).column(0).to_pylist()}
        ck(len(parents)==n,'old files unavailable')
        guards[name]=parents
    ab=set(prev['qid_to_parent'].values())
    roots=r4['dev32']+r4['confirm72']
    r4parents={x['parent'] for x in roots}
    ck(len(ab)==52 and ab<=guards['validation'],'old panels unmapped')
    ck(len(r4parents)==104 and r4parents<=guards['old_train_1_2'],'R4 mismatch')
    read_spec=json.loads((R18/'DOC_CANDIDATE_SOURCE_AUDIT_SPEC_v1.json').read_bytes())
    ck(read_spec['question_or_answer_values_projected'] is False,'not a parent-only guard')
    prior=set()
    for f in sorted(R18.glob('*parent*jsonl')):
        b=f.read_bytes()
        if 'reserve' in f.name:ck(H(b)=='695b37f0e4a0e7cc5c861f87402c9ad188b04b793f6b902200fdce4215ecb08c','unknown reserve projection')
        checks[f.name]=H(b)
        for line in b.splitlines():
            r=json.loads(line)
            ck(set(r)<={'dataset','source_cluster_id','source_id','original_image_sha256'},'exclusion metadata only')
            if r['dataset']=='docvqa':prior.add(H(r['source_cluster_id'].split(':')[-1]))
    ck(len(checks)==11 and len(prior)==993,'unexpected R18 identities')
    guards['r18_exclusions']=prior
    p179=[s.decode() for f in (V/'p179_data/api').glob('*.json') for s in re.findall(rb'"ucsf_document_id"\s*:\s*"([A-Za-z0-9_]+)"',f.read_bytes())]
    ck(len(p179)==4000 and len(set(p179))==661,'P179 identity inventory')
    guards['p179']={H(s) for s in p179}
    dh=set(json.loads((V/'p179_data/exclusion_hashes.json').read_bytes()))
    ck(len(dh)==280,'P166 identity inventory')
    dh.update(x['dhash64'] for x in roots)
    rgb={x['rgb'] for x in roots}
    img={p.stem for parent in TD.iterdir() if parent.is_dir() and (parent.name.startswith("docvqa_") or parent.name=='round8_doc_train64') for p in (parent/"images").glob('*') if p.is_file()}
    img.update(x['image'] for x in roots)
    img.update(json.loads(l)['image_sha256']for l in LOC.open(encoding='utf8'))
    img.update(prev['image_to_parent'])
    for f in [ROOT/'VisContract_再研究/第二任务/sources.lock.json',ROOT/'VisContract_再研究/新图表样本/info_dev48.lock.json']:
        rec=json.loads(f.read_bytes());img.update(r['image'] for k in ('dev','reserve') for r in rec.get(k,[]))
    return guards,img,dh,rgb,checks,ab,r4parents
def plan():
    pf=source()
    docrows=defaultdict(list)
    fields=['ucsf_document_id','ucsf_document_page_no','questionId','docId','data_split']
    data=pf.read(columns=fields).to_pylist()
    for i,r in enumerate(data):
        ck(r['data_split']=='train' and str(r['questionId']).isdigit(),'wrong row')
        docrows[H(r['ucsf_document_id'])].append((i,r))
    ck(len(docrows)==638 and len(data)==3288 and len({r['questionId'] for r in data})==3288,'source geometry')
    guards,img,dh,rgb,projections,ab,r4=make_guards()
    candidates=set(docrows)
    counts={'initial_parents':len(candidates)}
    for name,values in guards.items():
        candidates-=values
        counts['after_'+name]=len(candidates)
    ranked=sorted(candidates,key=lambda d:H(SEED+'/parent/'+d))
    # One page per parent, then one question per page, both chosen by IDs only.
    first=[]
    for d in ranked:
        entries=docrows[d]
        page=min({x['ucsf_document_page_no']for _,x in entries},key=lambda x:H(SEED+'/page/'+d+'/'+str(x)))
        i,r=min((row for row in entries if row[1]['ucsf_document_page_no']==page),key=lambda u:H(SEED+'/question/'+str(u[1]['questionId'])))
        first.append((d,i,r))
    selected=[];skips=Counter()
    for start in range(0,len(first),112):
        part=first[start:start+112]
        binary={j:r['image']['bytes'] for j,r in read_rows(pf,{i for d,i,r in part},['image'])}
        for d,i,r in part:
            if len(selected)==192:break
            b=binary[i];h=H(b)
            if h in img:skips['image_sha']+=1;continue
            with Image.open(io.BytesIO(b)) as im:
                wh=list(im.size);fmt=im.format;dd=dhash(im)
                rh=H(im.convert("RGB").tobytes())
            if rh in rgb:skips['RGB']+=1;continue
            if any((dd^a).bit_count()<=2 for a in dh):skips['dhash_near']+=1;continue
            dh.add(dd);img.add(h);rgb.add(rh)
            selected.append(dict(index=len(selected),parent=d,row=i,docId=r['docId'],page=str(r['ucsf_document_page_no']),
                                 qid="docfresh:"+str(r['questionId']),sha=h,rgb=rh,dhash64=dd,wh=wh,format=fmt,bytes=len(b)))
        if len(selected)==192:break
    prior=json.loads(OLDLOCK.read_bytes())
    ck(len(selected)==192 and selected[:96]==prior['selected'],'old prefix mismatch')
    ck(all(prior[k]==v for k,v in [('seed',SEED),('counts',counts),('guards',{key:H(enc(sorted(v))) for key,v in guards.items()}),('r18_projections',projections)]),'prior exclusions changed')
    ck(all(len({x[f] for x in selected})==192 for f in ['parent','row','docId','qid','sha','rgb','dhash64']),'panel overlap')
    ranks=[ranked.index(x["parent"])+1 for x in selected]
    ck(ranks==sorted(ranks) and ranks[:96]==list(range(1,97)),'ordering')
    skipped=sorted(set(range(1,ranks[-1]+1))-set(ranks))
    selected=[dict(x,index=n,qid=x["qid"].replace("docfresh:","docphase:"),eligible_rank=ranks[n+96]) for n,x in enumerate(selected[96:])]
    parents={x['parent']for x in selected}
    ck(len(parents)==96 and parents.isdisjoint(ab|r4|set.union(*guards.values())),'parent leakage')
    ck(len({x['docId'] for x in selected})==96 and len({x['qid']for x in selected})==96,'duplicate IDs')
    rec=dict(seed=SEED,revision=REV,parquet=PATH.name,source_sha256=SHA,counts=counts,skips=dict(skips),
        selected=selected,guards={k:H(enc(sorted(v))) for k,v in guards.items()},r18_projections=projections,
        r4_sha256=digest(R4),ab_sha256=digest(ORIGINAL/'old_doc_parent.json'),old_lock=PRIOR_SHA,skipped_eligible_ranks=skipped,old_prefix_matches=96,overlap=dict(calibration_and_DocB_parents=len(ab&parents),r4_parents=len(r4&parents)))
    print('eligible ranks',ranks[96],ranks[-1],skipped)
    ck(H(enc(rec))=="d35b47cff41e6245e3b015d702b9187bf63543c1e85d937999a5f6141b61c62a","phase membership changed")
    save(LOCK.name,enc(rec))
    print('locked',counts,dict(skips),H(enc(rec)),flush=True)
    return rec
def export():
    d=plan();lock=d['selected']
    chosen={r['row']:r for r in lock}
    rows=dict(read_rows(source(),chosen,['image','question','questionId','ucsf_document_id','docId']))
    idx=[];mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_STORED) as z:
        for x in lock:
            i=x['index'];r=rows[x['row']];b=r['image']['bytes']
            ck(H(b)==x['sha'] and H(r['ucsf_document_id'])==x['parent'] and r['docId']==x['docId'],'wrong image')
            ck('docphase:'+str(r['questionId'])==x['qid'] and r['question'].strip(),'question missing')
            idx.append(dict(id=str(i),sha=x['sha'],qs=[dict(id=x['qid'],q=r['question'])]))
            z.writestr(zipfile.ZipInfo(f"{i}.jpg"),b)
        z.writestr(zipfile.ZipInfo("index.json"),enc(idx))
    side=enc([dict(index=i,**x) for i,x in enumerate(idx)])
    with zipfile.ZipFile(mem)as z:
        ck(z.testzip() is None and len(z.infolist())==97 and all(f.compress_type==0 for f in z.infolist()),"bad ZIP")
        ck(json.loads(z.read("index.json"))==idx,"bad index")
        for row in idx:
            b=z.read(row['id']+'.jpg')
            ck(H(b)==row['sha'],"bad archived bytes")
            with Image.open(io.BytesIO(b)) as im:im.verify()
    save(OUT.name,mem.getvalue());save(QUEST.name,side)
    print('zip',OUT.stat().st_size,digest(OUT),'sidecar',digest(QUEST))
    print('formats',Counter(x['format']for x in lock),'pixels',min(a*b for a,b in (x['wh'] for x in lock)),statistics.median(a*b for a,b in (x['wh'] for x in lock)),max(a*b for a,b in (x['wh'] for x in lock)))
if __name__=="__main__":export()
