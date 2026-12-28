"""Build an image-disjoint paired VizWiz-grounding panel via exact byte ranges only.
No archived Python is executed. Literal metadata for normalization is read as data only.
"""
from pathlib import Path
from urllib.request import Request,urlopen
from zipfile import ZipFile
import hashlib,json,io,struct,re,zlib,math
from collections import Counter,defaultdict
HOME="https://vizwiz.cs.colorado.edu/VizWiz_final/"
def sha(x): return hashlib.sha256(x).hexdigest()
def ensure(flag,msg):
    if not flag:raise ValueError(msg)
class RangeZip:
    def __init__(self,url):
        self.url=url
        with urlopen(Request(url,method="HEAD"),timeout=15)as r:self.size=int(r.getheader('Content-Length'))
        tail=self.fetch(self.size-4096,self.size-1)
        i=tail.rindex(b'PK\x05\x06')
        magic,vol1,vol2,a,n,length,pos,comment=struct.unpack_from('<4s4H2IH',tail,i)
        ensure(vol1==vol2==comment==0 and a==n and pos+length+22==self.size and length<4000000,"Invalid directory")
        self.offset=pos
        data=self.fetch(pos,self.size-1)
        self.central=sha(data)
        self.zip=ZipFile(io.BytesIO(data))
        self.members={x.filename:x for x in self.zip.infolist()}
        ensure(len(self.members)==n,'Duplicate member')
    def fetch(self,lo,hi):
        ensure(0<=lo<=hi<self.size and hi-lo<6000000,"Range exceeds cap")
        req=Request(self.url,headers={"Range":f"bytes={lo}-{hi}","Accept-Encoding":"identity"})
        with urlopen(req,timeout=28)as r:
            ensure(r.status==206 and r.getheader("Content-Range")==f"bytes {lo}-{hi}/{self.size}", "Range unsupported")
            data=r.read(hi-lo+2)
            ensure(len(data)==hi-lo+1,"Truncated response")
            return data
    def get(self,name):
        item=self.members[name]
        lo=self.offset+item.header_offset
        ensure(item.file_size<6000000 and item.compress_type in (0,8),"Unsupported data")
        data=self.fetch(lo,min(self.size-1,lo+item.compress_size+511))
        ensure(data[:4]==b'PK\x03\x04',"Wrong local header")
        m,h=struct.unpack_from('<HH',data,26)
        ensure(data[30:30+m].decode()==name,"Wrong local filename")
        start=30+m+h
        b=data[start:start+item.compress_size]
        if len(b)<item.compress_size:b+=self.fetch(lo+start+len(b),lo+start+item.compress_size-1)
        out=zlib.decompress(b,-15)if item.compress_type==8 else b
        ensure(len(out)==item.file_size and zlib.crc32(out)==item.CRC,"CRC failure")
        return out

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from PIL import Image
import ast, argparse, time, os
import unicodedata
ROOT=Path(__file__).resolve().parent
SEED='VisContract/R8/Viz/val/20261228/v1'
LABELS=HOME+'VizWiz_grounding/annotations.zip'
PHOTOS=HOME+'images/val.zip'
GEOSHA='9cea4eecd113039c24960480b82dabc7bdfd3003d1d77c18372dbae4c4528c3d'
INDEXSHA='68bc49687f61accd2f3a644ea7dd53b29be8b4ba7255b1528478eadd59e3c5c4'
SCRIPT_SHA='d26ef7ac2db06351444c3531f8d95fd9c454423fbcb9fd5dd984f12281146694'

def enc(x):
    return (json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True)+'\n').encode()

def rank(*x):
    return sha('/'.join((SEED,*x)).encode())

def store(name,x):
    ensure(Path(name).name==name,'unexpected output')
    p=ROOT/name
    if p.exists():
        ensure(p.read_bytes()==x,'different artifact already exists '+name)
    else:
        with p.open('xb')as f:f.write(x)

def retry(call):
    for i in range(4):
        try:return call()
        except Exception as exc:
            error=exc
            time.sleep(i+1)
    raise error

def reference_data():
    def official():
        z=RangeZip(HOME+'vqa_data/Annotations.zip')
        ensure(z.central=='a74824ee95901ac3416663f144ec05be0e0b10aa39b44e6115b417d6c792584d','VQA annotation inventory')
        blob=z.get('val.json')
        return {r['image'][:-4]:r for r in json.loads(blob)},sha(blob)
    def ground():
        with urlopen(LABELS,timeout=30)as r:blob=r.read(1121581)
        ensure(sha(blob)==GEOSHA,'Grounding archive changed')
        return {Path(k).stem:r for k,r in json.loads(ZipFile(io.BytesIO(blob)).read('val_grounding.json')).items()}
    def api():
        z=RangeZip(HOME+'vqa_data/API.zip')
        b=z.get('PythonEvaluationTools/vqaEvaluation/vqaEval.py')
        ensure(sha(b)==SCRIPT_SHA,'Official metric changed')
        # Read four constant dictionaries/lists. No imports or Python statements are run.
        s=b.decode('utf8')
        fields={}
        for key in ('articles','manualMap','contractions','punct'):
            m=re.search(r'self\.'+key+r'\s*=\s*(\{.*?\}|\[.*?\](?=\s*\n))',s,flags=re.S)
            fields[key]=ast.literal_eval(m[1])
        return fields
    with ThreadPoolExecutor(3)as pool:
        g,(raw,vhash),params=pool.map(retry,(ground,official,api))
    ensure(len(g)==1131 and len(raw)==4319 and set(g)<=set(raw) and vhash=='f96a6a42da56fa067d023ec25a841df840d6c5989b1b0e7b0e6f0d269c617ab7','unexpected split')
    return g,raw,params,vhash

def area(r):
    a=r['answer_grounding']
    return abs(sum(p['x']*q['y']-p['y']*q['x']for p,q in zip(a,a[1:]+a[:1])))/(2*r['width']*r['height'])

def simplify(x):
    numerals=dict(zip('zero one two three four five six seven eight nine ten'.split(),map(str,range(11))))
    return ' '.join(numerals.get(t,t)for t in re.findall(r'[a-z0-9]+',unicodedata.normalize('NFKC',x).casefold())
                    if t not in {'a','an','the'})

def normalize(answer,params):
    text=answer.replace('\n',' ').replace('\t',' ').strip()
    result=text
    comma=bool(re.search(r'\d,\d',text))
    for p in params['punct']:
        result=result.replace(p,''if comma or p+' ' in text or ' '+p in text else ' ')
    # The official code passes re.UNICODE as the positional count argument (32).
    result=re.sub(r'(?!<=\d)\.(?!\d)','',result,count=32)
    out=[params['manualMap'].get(s,s)for s in result.lower().split()]
    return ' '.join(params['contractions'].get(s,s)for s in out if s not in params['articles'])

def choose(meta,official,params):
    groups=defaultdict(list)
    rejected=Counter()
    for uid,r in meta.items():
        if uid not in official or r['question']!=official[uid]['question']:
            rejected['identity']+=1
            continue
        votes=[x['answer']for x in official[uid]['answers']]
        ref=r['most_common_answer']
        top=normalize(ref,params)
        if len(votes)!=10 or not top or top in ('unanswerable','unsuitable image') or votes.count(top)<4:
            rejected['low_consensus']+=1
            continue
        geom=r['answer_grounding']
        if not (.01<=area(r)<.5 and len(geom)>=3 and all(0<=z['x']<=r['width'] and 0<=z['y']<=r['height']for z in geom)):
            rejected['area_or_coordinate']+=1
            continue
        allvotes=votes+r['answers']
        refs=set(allvotes)|{normalize(s,params)for s in allvotes}|{simplify(s)for s in allvotes}
        refs.discard('')
        groups[r['question']].append((uid,refs))
    options=[]
    for q,group in groups.items():
        pairs=[]
        for (a,x),(b,y)in combinations(group,2):
            if x.isdisjoint(y):
                left,right=sorted((a,b),key=lambda uid:rank('side',uid))
                pairs.append((rank('pair',left,right),left,right))
        if pairs:
            _,left,right=min(pairs)
            options.append((rank('question',q),q,left,right))
    # One pair per exact prompt, normalized variants deferred.
    selected=[]
    seen=set()
    for _,q,a,b in sorted(options):
        form=simplify(q)
        if form in seen:
            continue
        seen.add(form)
        selected.append((a,b))
    unique=len(selected)
    if len(selected)<32:
        selected.extend((a,b)for _,q,a,b in sorted(options) if (a,b)not in selected)
    print('selection',len(groups),len(options),unique,dict(rejected),flush=True)
    ensure(len(selected)>=32,'Not enough distinct prompts')
    return selected[:32],dict(eligible_prompts=len(options),distinct_normalized=unique,reject=dict(rejected))

def build():
    meta,official,params,vhash=reference_data()
    selected,counters=choose(meta,official,params)
    ensure(sha(enc(selected))=='0a72bcccd24d9d649e1b9f92943fd25dcb4a10e558dd6634157c37f4e49526ee','Selection changed')
    photos=retry(lambda:RangeZip(PHOTOS))
    ensure(photos.central==INDEXSHA and photos.size==3488913457,'photo index changed')
    ids=[v for pair in selected for v in pair]
    ensure(len(set(ids))==64,'reused image')
    selected_info=[]
    questions=set()
    for i,uid in enumerate(ids):
        ref=meta[uid]
        votes=[v['answer']for v in official[uid]['answers']]
        top=normalize(ref['most_common_answer'],params)
        name='val/'+uid+'.jpg'
        ensure(name in photos.members and votes.count(top)>=4,'wrong identity or consensus')
        questions.add(ref['question'])
        selected_info.append(dict(index=i,pair=i//2,partner=i^1,source=uid,qid=f"r8viz:{i:03d}",
            votes=votes,most_common=top,grounding_votes=ref['answers'],width=ref['width'],height=ref['height'],
            area=area(ref),polygon=[[p['x'],p['y']]for p in ref['answer_grounding']],
            crc=photos.members[name].CRC,original_bytes=photos.members[name].file_size))
    ensure(len(questions)==32,'duplicated question group')
    plan=dict(seed=SEED,selection=sha(enc(selected)),source=LABELS,labels_sha=GEOSHA,photos=PHOTOS,
              size=photos.size,index_sha=photos.central,metric_sha=SCRIPT_SHA,vqa_sha=vhash,
              counters=counters,items=selected_info,normalizer=params)
    store('grounding.local.json',enc(plan))
    print('locked',sha(enc(plan)),sum(r['original_bytes'] for r in selected_info),'bytes before archive',flush=True)
    def image(uid):
        return retry(lambda: photos.get('val/'+uid+'.jpg'))
    # Rebuilding locally reuses existing bytes only after rechecking the original CRC and metadata.
    output=ROOT/'viz64.zip'
    if output.is_file():
        with ZipFile(output)as previous:
            blobs=[previous.read(str(i)+'.jpg') for i in range(64)]
    else:
        with ThreadPoolExecutor(5)as pool:
            blobs=[]
            for i,b in enumerate(pool.map(image,ids)):
                blobs.append(b)
                if i%8==7:print('fetched',i+1,flush=True)
    buf=io.BytesIO()
    index=[]
    pixels=set()
    geometry=[]
    with ZipFile(buf,'w',compression=0)as z:
        import zipfile
        for i,(b,uid,item)in enumerate(zip(blobs,ids,selected_info,strict=True)):
            ensure(len(b)==item['original_bytes'] and zlib.crc32(b)==item['crc'],'wrong raw image')
            with Image.open(io.BytesIO(b))as im:
                exif=int(im.getexif().get(274,1))
                display=im.size[::-1] if exif in (5,6,7,8) else im.size
                geometry.append(dict(index=i,raw=list(im.size),display=list(display),exif=exif,
                                     official=[item['width'],item['height']],format=im.format))
                pixels.add(sha(im.convert('RGB').tobytes()))
            z.writestr(zipfile.ZipInfo(f'{i}.jpg'),b)
            index.append(dict(id=str(i),sha=sha(b),qs=[dict(id=item['qid'],q=meta[uid]['question'])]))
        ensure(len(pixels)==len({r["sha"]for r in index})==64,'duplicate images')
        ensure(all(index[i]['qs'][0]['q']==index[i+1]['qs'][0]['q']for i in range(0,64,2)),'mismatched prompt')
        z.writestr(zipfile.ZipInfo('index.json'),enc(index))
    side=enc([dict(index=i,**r)for i,r in enumerate(index)])
    store('viz64.zip',buf.getvalue())
    store('viz64.json',side)
    store('geometry.local.json',enc(geometry))
    print('orientations',dict(Counter(g['exif'] for g in geometry)),flush=True)
    for g in geometry:
        ensure(g['display']==g['official'] and g['format']=='JPEG',f"dimensions {g}")
    print('zip',len(buf.getvalue()),sha(buf.getvalue()),'questions',len(side),sha(side),flush=True)


if __name__=='__main__':
    build()
