"""Deterministic DocVQA split. Lock identities before exporting question text. Never read answers."""
import hashlib, importlib.util, io, json, statistics, zipfile
from collections import defaultdict, Counter
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PARQUET=HERE/'train-00003-of-00012.parquet'
REV='539088ef8a8ada01ac8e2e6d4e372586748a265e'
SHA='9f05b9bb30aa9467178d7505757cd7582d07cb44d421e31556f8d27334642e42'
SIZE=327482106
SEED='VisContract/R7/doc_new96/v1/20261228'
LOCK=HERE/'selection.lock'
ZIP=HERE/'doc_new96.zip'
SIDE=HERE/'doc_new96.json'
INPUTS={
 'R5/Doc_holdout/doc_fresh96.zip':'2a17bdb8e32dd701794f618dfe965fe4ea5943ddeabcf6949920234a7dd801d4',
 'R5/Doc_phase/doc_phase96.zip':'83605dea573ea3ddc802211f6e922d7c5e24896acc99bcdb4ea11e02580212aa',
 'R5/Doc_ring/doc_ring96.zip':'f3a789177accc7e8d08e33d9388499ef4f224f4a54d67234d44b61fb67f3ae49',
 'R6/Doc_test/doc_test96.zip':'2d20f835ee2a2d4a05cb6e4ae488e05bcc7bc08d9db66f0254f9a6f863f412c4'}
META=['ucsf_document_id','ucsf_document_page_no','questionId','docId','data_split']
def check(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pinned(module,f,h):
    check(digest(f)==h,'unexpected helper '+f.name)
    spec=importlib.util.spec_from_file_location(module,f)
    o=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(o)
    return o
phase=pinned('_r7guards',ROOT/'R5/Doc_phase/prepare_phase.py',
             'aa9148035d681336572a4fd875023c8d673bafdb46d4f1b1b2628c817663b940')
H,enc=phase.H,phase.enc
def source():
    check(PARQUET.stat().st_size==SIZE and digest(PARQUET)==SHA,'incorrect source')
    return pq.ParquetFile(PARQUET)
def save(p,blob):
    check(p.parent==HERE and p in (LOCK,ZIP,SIDE),'incorrect target')
    if p.exists():check(p.read_bytes()==blob,'would change '+p.name)
    else:
        with p.open('xb') as f:f.write(blob)
def image_info(b):
    with Image.open(io.BytesIO(b)) as im:
        return dict(sha=H(b),dhash64=phase.dhash(im),rgb=H(im.convert('RGB').tobytes()),
                    wh=list(im.size),format=im.format,bytes=len(b))
def history():
    guards,sha,dh,rgb,projections,ab,r4=phase.make_guards()
    before=phase.source().read(columns=META).to_pylist()
    guards['all_train10']={H(v['ucsf_document_id']) for v in before}
    check(len(guards['all_train10'])==638,'wrong shard 10 identity inventory')
    qmap={str(v['questionId']):v for v in before}
    pages={v['docId']for v in before}
    old=defaultdict(set)
    for pathname,sig in INPUTS.items():
        zpath=ROOT/pathname
        check(digest(zpath)==sig,'old panel mismatch')
        with zipfile.ZipFile(zpath) as z:
            idx=json.loads(z.read('index.json'))
            check(len(idx)==96,'wrong panel count')
            for v in idx:
                q=v['qs'][0]['id'].split(':')[-1]
                record=qmap[q]
                info=image_info(z.read(v['id']+'.jpg'))
                check(v['sha']==info['sha'],'old input hash')
                for key in ('sha','rgb','dhash64'):old[key].add(info[key])
                old['q'].add(q);old['parent'].add(H(record['ucsf_document_id']))
                old['docId'].add(record['docId'])
    check(all(len(g)==384 for g in old.values()),'old set not unique')
    sha.update(old['sha']);dh.update(old['dhash64']);rgb.update(old['rgb'])
    return guards,sha,dh,rgb,projections,old,set(qmap),pages
def plan():
    pf=source()
    source_rows=pf.read(columns=META).to_pylist()
    groups=defaultdict(list)
    for i,r in enumerate(source_rows):
        check(r['data_split']=='train' and str(r['questionId']).isdigit(),'source split')
        groups[H(r['ucsf_document_id'])].append((i,r))
    check(len(source_rows)==3289 and len(groups)==473 and len({r['questionId']for r in source_rows})==3289,'source changed')
    guards,images,hashes,rgb,projections,old,oldids,oldpages=history()
    eligible=set(groups);counts={'initial_parents':len(eligible)}
    for name,guard in guards.items():
        eligible-=guard;counts['after_'+name]=len(eligible)
    check(len(eligible)==403,'historical exclusions changed')
    first=[]
    for rank,p in enumerate(sorted(eligible,key=lambda h:H(SEED+'/parent/'+h)),1):
        candidates=groups[p]
        page=min({r['ucsf_document_page_no'] for _,r in candidates},key=lambda q:H(SEED+'/page/'+p+'/'+str(q)))
        i,r=min((x for x in candidates if x[1]['ucsf_document_page_no']==page),key=lambda z:H(SEED+'/question/'+str(z[1]['questionId'])))
        first.append((rank,p,i,r))
    chosen=[];skipped=[];new_dh=[];vs_old=[];vs_guard=[];internal=[]
    basehashes=set(hashes)
    for start in range(0,len(first),112):
        cur=first[start:start+112]
        images_by_row={i:r['image']['bytes'] for i,r in phase.read_rows(pf,{x[2] for x in cur},['image'])}
        for rank,p,i,r in cur:
            attrs=image_info(images_by_row[i]);dh=attrs['dhash64'];q=str(r['questionId'])
            near=min((a^dh).bit_count() for a in hashes)
            reason=('qid' if q in oldids else 'page' if r['docId'] in oldpages else
                    'sha' if attrs['sha'] in images else 'rgb' if attrs['rgb']in rgb else
                    'dhash' if near<=2 else '')
            if reason:
                skipped.append([rank,reason]);continue
            vs_old.append(min((a^dh).bit_count()for a in old['dhash64']))
            vs_guard.append(min((a^dh).bit_count()for a in basehashes))
            internal.extend((a^dh).bit_count() for a in new_dh)
            new_dh.append(dh);hashes.add(dh);images.add(attrs['sha']);rgb.add(attrs['rgb'])
            oldpages.add(r['docId']);oldids.add(q)
            chosen.append(dict(index=len(chosen),rank=rank,parent=p,row=i,docId=r['docId'],
                               page=str(r['ucsf_document_page_no']),qid='r7doc:'+q,**attrs))
            if len(chosen)==96:break
        if len(chosen)==96:break
    check(len(chosen)==96 and all(len({r[k]for r in chosen})==96 for k in
          ('parent','docId','row','qid','sha','rgb','dhash64')),'new set not unique')
    for key in ('parent','docId','sha','rgb','dhash64'):
        check(not old[key]&{r[key]for r in chosen},'repeated '+key)
    check(not old['q']&{r['qid'].split(':')[-1]for r in chosen},'repeated question')
    return dict(seed=SEED,revision=REV,parquet=PARQUET.name,sha256=SHA,counts=counts,source_rows=len(source_rows),
                old_source_coverage={k:len(v)for k,v in old.items()},old_zips=INPUTS,
                guards={k:H(enc(sorted(v)))for k,v in guards.items()},prior_projections=projections,
                min_dhash=dict(previous384=min(vs_old),all_guards=min(vs_guard),internal=min(internal)),
                rejected=skipped,selected=chosen)
def freeze():
    rec=plan();save(LOCK,enc(rec))
    print('lock',digest(LOCK),rec['counts'],rec['min_dhash'],rec['rejected'],flush=True)
    return rec
def export():
    rec=freeze()
    picked=rec['selected']
    raw=dict(phase.read_rows(source(),{v['row'] for v in picked},['image','question']+META))
    idx=[];mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_STORED) as pack:
        for row in picked:
            r=raw[row['row']];b=r['image']['bytes']
            check(H(b)==row['sha'] and H(r['ucsf_document_id'])==row['parent'] and r['docId']==row['docId'],'misbound page')
            check('r7doc:'+str(r['questionId'])==row['qid'] and bool(r['question'].strip()),'misbound question')
            item=dict(id=str(row['index']),sha=row['sha'],qs=[dict(id=row['qid'],q=r['question'])])
            idx.append(item);pack.writestr(zipfile.ZipInfo(item['id']+'.jpg'),b)
        pack.writestr(zipfile.ZipInfo('index.json'),enc(idx))
    save(ZIP,mem.getvalue());save(SIDE,enc([dict(index=i,**x) for i,x in enumerate(idx)]))
    area=[r['wh'][0]*r['wh'][1] for r in picked]
    print('zip',digest(ZIP),ZIP.stat().st_size,'json',digest(SIDE),SIDE.stat().st_size)
    print('pixels',min(area),statistics.median(area),max(area),'formats',Counter(x['format']for x in picked))
if __name__=='__main__':export()
