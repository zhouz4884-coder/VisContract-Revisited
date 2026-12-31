"""Offline staging for TAT-DQA train under the separate R15 source lock.
Run on the score host only. No input from any historical dataset is required.
Only the two train resources from the pinned author release are contacted.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import binascii, hashlib, io, json, os, re, struct, time, zlib

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / '_new'
REV = 'bc46208b22f0bfe47152c98fd0938d238ce868c2'
BASE = 'https://huggingface.co/datasets/next-tat/TAT-DQA/resolve/' + REV + '/'
LABEL = 'tatdqa_dataset_train.json'
DOCS = 'tatdqa_docs_train.zip'
TOTAL = 1172553879
CENTRAL = 1171778134
N = 96
SEED = 150101
LABEL_HASH = '3025b4ca9c3c87f5ecd2c504371e1ee92929ef1f31d8a3ac38bc3a5376582fab'
CD_HASH = '602aa52e45d51ce051de1c1db35b6d0c7fd7e104069cca4d255f4c79a339bee9'
LINKED = '412dde804ec9d5888b888a9d7179f2157bc2679b92379f9804e6f2062e7237d9'


def chk(x,msg):
    if not x:
        raise ValueError(msg)


def jd(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def stable(kind,*inputs):
    return sha(jd([SEED,kind,*inputs]))


def write(f,b):
    chk((f.is_relative_to(HERE) or f.is_relative_to(WORK)) and f.resolve()==f,'output path')
    f.parent.mkdir(exist_ok=True,parents=True)
    if f.exists():
        chk(f.read_bytes()==b,'immutable output changed')
    else:
        temp=f.with_name(f.name+'.part.'+str(os.getpid()))
        with temp.open('xb') as h:
            h.write(b); h.flush(); os.fsync(h.fileno())
        os.link(temp,f); temp.unlink()
    return sha(b)


def fetch(filename,start=None,end=None):
    import requests
    chk(filename in (LABEL,DOCS),'source outside train')
    if filename==DOCS:
        chk(type(start) is int and type(end) is int and 0<=start<=end<TOTAL,'train range')
        headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
    else:
        headers={}
    for r in range(6):
        try:
            with requests.get(BASE+filename,headers=headers,timeout=45,stream=True) as a:
                if filename==DOCS:
                    chk(a.status_code==206 and a.headers.get('content-range')==f'bytes {start}-{end}/{TOTAL}','range')
                    chk(any(q.headers.get('x-linked-etag','').strip('"')==LINKED for q in a.history),'release hash')
                    b=a.content
                    chk(len(b)==end-start+1,'response length')
                    return b
                chk(a.status_code==200,'annotation HTTP')
                return a.content
        except (requests.RequestException, ValueError):
            time.sleep(1+r)
    raise RuntimeError('train transfer failed; do not skip a document because of a network issue')


def source(file,name,h,*a):
    f=WORK/file
    chk(f.resolve()==f,'input path')
    b=f.read_bytes() if f.is_file() else fetch(name,*a)
    chk(sha(b)==h,'source checksum')
    write(f,b)
    return b


def read_index():
    b=source('central.bin',DOCS,CD_HASH,CENTRAL,TOTAL-1)
    end=struct.unpack('<4s4H2IH',b[-22:])
    chk(end==(b'PK\x05\x06',0,0,6863,6863,TOTAL-CENTRAL-22,CENTRAL,0),'central directory')
    off=0; allfiles={}
    for _ in range(end[4]):
        a=struct.unpack_from('<4s6H3I5H2I',b,off)
        chk(a[0]==b'PK\x01\x02' and a[3]==0,'zip headers')
        k=b[off+46:off+46+a[10]].decode()
        chk(k.startswith('train/') and k not in allfiles,'train member')
        allfiles[k]=a
        off+=46+sum(a[10:13])
    chk(off==len(b)-22,'central size')
    offs=sorted(a[-1] for a in allfiles.values())
    past=dict(zip(offs,offs[1:]+[CENTRAL]))
    return {k:(v,past[v[-1]]) for k,v in allfiles.items()}


def image(uid,entry):
    from PIL import Image
    chk(re.fullmatch(r'[a-f0-9]{32}',uid),'uid')
    f=WORK/'train_png'/(uid+'.png')
    chk(f.resolve()==f,'png path')
    info,past=entry
    if f.exists():
        b=f.read_bytes()
    else:
        start=info[-1]
        raw=fetch(DOCS,start,past-1)
        hdr=struct.unpack_from('<4s5H3I2H',raw)
        chk(hdr[0]==b'PK\x03\x04' and hdr[2:4]==(0,8) and hdr[6:9]==info[7:10],'local header')
        chk(raw[30:30+hdr[9]].decode()==f'train/{uid}_1.png','image identity')
        offset=30+hdr[9]+hdr[10]
        chk(offset+info[8]==len(raw),'zlib boundary')
        b=zlib.decompress(raw[offset:],-15)
    chk(len(b)==info[9] and binascii.crc32(b)==info[7],'CRC')
    with Image.open(io.BytesIO(b)) as im:
        chk(im.format=='PNG' and min(im.size)>0,'image')
        size=list(im.size)
        pixels=sha(jd(size)+im.convert('RGB').tobytes())
    write(f,b)
    return b,size,pixels


def canon(t):
    return ' '.join(t.casefold().split())


def eligible(q):
    return (q['answer_type']=='span' and len(q['answer'])==1 and not q['scale']
            and not q['req_comparison'] and not q['derivation']
            and 0<len(q['answer'][0].strip())<=35 and len(q['answer'][0].split())<=6)


def schedule():
    rows=json.loads(source(LABEL,LABEL,LABEL_HASH))
    files=read_index()
    groups=defaultdict(list)
    counts=defaultdict(int)
    for row in rows:
        d=row['doc']; uid=d['uid']
        if d['page']!=1:
            continue
        choices=[q for q in row['questions'] if eligible(q)]
        if len({canon(q['answer'][0]) for q in choices})<2:
            continue
        counts['eligible_metadata']+=1
        if 'train/'+uid+'_2.png' in files:
            counts['multipage_excluded']+=1
            continue
        fn='train/'+uid+'_1.png'
        if fn not in files:
            counts['missing_primary']+=1
            continue
        s=d['source']
        chk('2019' in s,'source year')
        pair=[]
        for q in sorted(choices,key=lambda q:stable('question',uid,q['uid'])):
            if all(canon(q['answer'][0])!=canon(t['answer'][0]) and
                   canon(q['question'])!=canon(t['question']) for t in pair):
                pair.append(q)
            if len(pair)==2:
                break
        if len(pair)==2:
            groups[s].append((uid,pair,files[fn]))
    active=[]
    for s in sorted(groups,key=lambda t: stable('source',t)):
        active.append((s,sorted(groups[s],key=lambda x:stable('page',s,x[0]))))
    counts['eligible_sources']=len(active)
    counts['eligible_pages']=sum(len(p) for _,p in active)
    return active,dict(counts)


def main():
    work_lock=dict(version='r15-tatdqa-train-v1',revision=REV,url=BASE,license='CC BY 4.0',
        reference='Zhu et al., Towards Complex Document Understanding by Discrete Reasoning, ACM MM 2022',
        scope='Only financial reports of 2019 from the separate TAT-DQA training release. No historical data or holdout checks.',
        source_files={LABEL:LABEL_HASH,DOCS:dict(size=TOTAL,range_index_sha256=CD_HASH,
          upstream_linked_etag=LINKED,read_policy='ZIP central index + chosen PNG member range, SHA pin on index and CRC on each member, not a whole ZIP fetch')},
        filters='doc.page=1, no second image, two distinct questions and normalized answers; single span, no scale, no derivation, no comparison, answer length 1..35 stripped, <=6 whitespace words',
        sample='First 96 different source names after SHA256 sorting. Per source take first eligible single-page PNG; exact RGB duplicates replaced by next page or source; no model-based exclusions.',
        keys="SHA256 compact UTF-8 JSON [150101,role,...] low to high. source:source, page:source,doc.uid, question:doc.uid,question.uid.",
        units='One report source per parent; not a guarantee of independent issuers or content. Both questions retain this fixed order.',
        policy='Original PNG and question strings only for readers. Offline ANLS against original single answer. Project metric, not official TAT-DQA leaderboard scoring.',
        n=N,seed=SEED,code=sha(Path(__file__).read_bytes()))
    active,counts=schedule()
    chk(len(active)>=N,'sample too small')
    work_lock['counts']=counts
    work_lock['rank_digest']=sha(jd([(sha(s.encode()),[(uid,[q['uid']for q in pair]) for uid,pair,_ in pages]) for s,pages in active]))
    dlock=write(HERE/'new15.lock.json',jd(work_lock)+b'\n')
    print('schedule',counts,dlock,flush=True)
    chosen=[];gold=[];prior=set();skips=[]
    def first(item):
        _,pages=item
        uid,_,entry=pages[0]
        return image(uid,entry)
    with ThreadPoolExecutor(max_workers=6) as pool:
        firsts=list(pool.map(first,active[:N]))
    for rank,(s,pages) in enumerate(active):
        for pos,(uid,pair,entry) in enumerate(pages):
            b,size,pixels=firsts[rank] if rank<N and pos==0 else image(uid,entry)
            if pixels in prior:
                skips.append(dict(rank=rank,page_rank=pos,why='duplicate RGB image'))
                continue
            prior.add(pixels)
            j=len(chosen); tag=f'i{j:03d}'
            src=sha(s.encode('utf-8'))
            h=write(WORK/'ready'/(tag+'.png'),b)
            payload=dict(j=j,sha=h,questions=[q['question'] for q in pair])
            pkt=write(WORK/'ready'/(tag+'.json'),jd(payload)+b'\n')
            chosen.append(dict(j=j,sha=h,packet=pkt,source=src,size=size))
            gold.append(dict(j=j,sha=h,packet=pkt,source=src,uid=uid,rank=rank,
               ids=[q['uid']for q in pair],labels=[q['answer']for q in pair]))
            break
        if len(chosen)==N:
            break
    chk(len(prior)==len({z['source']for z in chosen})==N,'incomplete or not source unique')
    g=write(WORK/'gold.json',jd(gold)+b'\n')
    manifest=dict(version='r15-tatdqa-train-v1',lock=dlock,rows=chosen,gold=g,skips=skips,n=N,
                  issuer_year=2019,scope='training split, single-page extractive subset for new development only')
    h=write(HERE/'new15_manifest.json',jd(manifest)+b'\n')
    print('ready',len(chosen),'replaced',len(skips),'manifest',h,flush=True)
    print('width',min(r['size'][0] for r in chosen),max(r['size'][0]for r in chosen),
          'height',min(r['size'][1] for r in chosen),max(r['size'][1]for r in chosen))


if __name__=='__main__':
    main()
