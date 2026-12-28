"""Deterministic TextVQA + TextOCR word-box subset. No checkpoints or predictions required."""
from pathlib import Path
from PIL import Image
from collections import defaultdict,Counter
from functools import lru_cache
import csv,json,io,zipfile,hashlib,importlib.util,math,re,unicodedata

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
SECOND=HERE.parents[1]/'第二任务'; REG=ROOT/'baseline_matrix_v3/configs/datasets/v3';TD=ROOT/'TrajKV/data'
OCR=HERE/'TextOCR_0.1_val.local'
OCR_URL='https://dl.fbaipublicfiles.com/textvqa/data/textocr/TextOCR_0.1_val.json'
ORIG=ROOT/'VisContract_P14_2/results/p93_textvqa_grouped_input/annotations/TextVQA_0.5.1_val.json'
METRIC=ROOT/'baseline_matrix_v3/code/vendor_textvqa_metric.py'
SEED='R8/TextVQA-TextOCR/20261228/v1'
OCR_SHA='0d04c1c9f5ba99e90be5b0df9ab34f6237b3fbc55443f263133d5c49b6435918'
ANNOT_SHA='4ceb5aadc1a41719d0a3e4dfdf06838bcfee1db569a9a65ee67d31c99893081d'
METRIC_SHA='b1a8e90abbf35e32e1e6c146c36c4a47ad72b71e73011f97cc3729aa1402b4c5'
POLICY_SHA='4b3338c19a0bb7933259e696a995124411c8611d62a1e87fa92b03d5a8937515'
def ck(test,reason):
    if not test:raise ValueError(reason)
def H(x):return hashlib.sha256(x.encode()if isinstance(x,str)else x).hexdigest()
def enc(x):return (json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode()
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(v)for v in p.open(encoding='utf8') if v.strip()]
def write(name,b):
    ck(name==Path(name).name,'bad path')
    file=HERE/name
    if file.exists():ck(file.read_bytes()==b,'refusing to change '+name)
    else:
        with file.open('xb')as f:f.write(b)
def fetch():
    if not OCR.exists():
        import requests
        r=requests.get(OCR_URL,timeout=(15,80));r.raise_for_status()
        ck(H(r.content)==OCR_SHA,'download mismatch')
        write(OCR.name,r.content)
    ck(H(OCR.read_bytes())==OCR_SHA,'changed TextOCR')
def order(stage,s):return H(SEED+'/'+stage+'/'+s)
def norm(s):return ' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold()))
def contains(s,sub):return ' '+sub+' ' in ' '+norm(s)+' '
def evaluator():
    ck(H(METRIC.read_bytes())==METRIC_SHA,'metric mismatch')
    spec=importlib.util.spec_from_file_location('_r8_mmf',METRIC)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.TextVQAAccuracyEvaluator()
ev=evaluator()
def score(raw,refs):
    ck(isinstance(raw,str)and len(refs)==10,'invalid prediction or references')
    return float(ev.eval_pred_list([dict(pred_answer=raw,gt_answers=refs)]))
def hashes(raw):
    with Image.open(io.BytesIO(raw))as im:
        ck(im.getexif().get(274,1)==1,'nonstandard image rotation')
        a=im.convert('L').resize((9,8)).tobytes()
        dh=sum(int(a[9*y+x]>a[9*y+x+1])<<(8*y+x)for y in range(8)for x in range(8))
        return H(im.convert('RGB').tobytes()),dh,im.size
def source():
    ck(H((HERE/'protocol.md').read_bytes())==POLICY_SHA,'changed protocol')
    fetch();o=read(OCR)
    ck(len(o['imgs'])==3124 and len(o['anns'])==149985 and sum(q['utf8_string']!='.'for q in o['anns'].values())==107802,'OCR coverage')
    ck(H(ORIG.read_bytes())==ANNOT_SHA,'changed official annotation')
    ck(H((SECOND/'sources.lock.json').read_bytes())=='e1978311fd5fad6eb5c3b7d50b1cfbeab85c06f05c782b902a33085b92ab06f9','old lock mismatch')
    lock=read(SECOND/'sources.lock.json')
    for k,h in lock['file_sha256'].items():ck(H((ROOT/k).read_bytes())==h,'old registry mismatch')
    ck(H((REG/'textvqa_full_refs.jsonl').read_bytes())=='aef61abdd3c73ff548b61a8497fe2497713a92b031dff60e92f5e6461fdaed0c','reference registry')
    raw={str(v['question_id']):v for v in read(ORIG)['data']}
    registry={q['id']:q for q in lines(REG/'textvqa_full_refs.jsonl')}
    g=defaultdict(list)
    for r in lines(REG/'textvqa_full_inputs.jsonl'):
        key=r['id'];k=r['source_id'];q=raw[key.split(':')[-1]];refs=registry[key]
        ck(q['question']==r['question'] and q['image_id']==k and q['image_width']==r['width'] and q['image_height']==r['height'],'annotation mismatch')
        ck(len(q['answers'])==10 and Counter(q['answers'])==Counter(refs['answers']),'vote mismatch')
        ck(r['source_cluster_id']==refs['source_cluster_id']=='textvqa:image:'+k and H(r['question'])==r['question_sha256'],'bad question record')
        r['refs']=q['answers'];g[k].append(r)
    ck(len(raw)==len(registry)==5000 and len(g)==3166,'wrong TextVQA version')
    pool={k for k,v in g.items()if len(v)==2 and v[0]['question']!=v[1]['question']}
    ck(len(pool)==1834,'wrong pair count')
    old={r['image_id']for r in lines(ROOT/'benchmark_samples/textvqa_samples.jsonl')}
    known={r['source'] for r in csv.DictReader((ROOT/'新课题_20261227/evidence/sources.tsv').open(encoding='utf-8-sig'),delimiter='\t') if r['domain']=='textvqa'}
    qsets=[('VisContract_legacy1000',old),('other_all250',{k for k,v in g.items()if H(v[0]['source_cluster_id'])in known}),
           ('fixed500',{r['source_id']for r in lines(REG/'textvqa_p2_inputs.jsonl')})]
    for d in ['round5_text64','round6_text256','textvqa_future256']:
        seen={v.stem for v in (TD/d/'images').iterdir()if v.is_file()}
        qsets.append((d,{k for k,v in g.items()if v[0]['original_image_sha256']in seen}))
    counts={'eligible':len(pool)};original=pool.copy()
    for key,ex in qsets:
        pool-=ex;counts['after_'+key]=len(pool)
    ck(counts==lock['counts'],'historical screening drift')
    prior={r['image']for part in ('dev','reserve')for r in lock[part]}
    path={p.stem:p for p in (TD/'textvqa_standard5000/images').iterdir()if p.is_file()}
    prior_rgb=set();prior_dh=set()
    for h in prior:
        raw=path[h].read_bytes();ck(H(raw)==h,'history image digest mismatch')
        rgb,dh,size=hashes(raw);prior_rgb.add(rgb);prior_dh.add(dh)
    pool={k for k in pool if g[k][0]['original_image_sha256']not in prior}
    counts['after_dev48_confirm96']=len(pool)
    counts['with_ocr']=len(pool&set(o['imgs']))
    ck(len(pool)==661 and counts['with_ocr']==656,'pool drift')
    return o,g,original,pool,counts,prior_rgb,prior_dh,path

def align(o,k,q):
    votes=Counter(norm(v)for v in q['refs'])
    word,n=votes.most_common(1)[0]
    if n<5 or list(votes.values()).count(n)>1 or word in ('','yes','no','unanswerable','unreadable','none','unknown'):return None
    annotations=[o['anns'][i]for i in o['imgToAnns'][k]]
    hits=[a for a in annotations if norm(a['utf8_string'])==word]
    if len(hits)!=1:return None
    a=hits[0];token=a['utf8_string'];mm=ev.answer_processor
    words=Counter(mm(t['utf8_string'])for t in annotations)
    other=Counter(mm(v)for v in q['refs'])
    key=mm(token)
    if not key or words[key]!=1 or other[key]!=max(other.values()) or score(token,q['refs'])<1-1e-10:return (None,)
    if any(n>=4 and t!=key and words[t] for t,n in other.items()):return (None,)
    im=o['imgs'][k];W,H0=im['width'],im['height']
    ck(k==a['image_id'] and (W,H0)==(q['width'],q['height']),'coordinate frame mismatch')
    x,y,w,h=a['bbox'];raw=[x/W,y/H0,(x+w)/W,(y+h)/H0]
    xy=[float(min(1,max(0,u)))for u in raw]
    ck(xy[2]>xy[0] and xy[3]>xy[1] and all(math.isfinite(v)for v in xy),'empty box')
    return dict(aid=a['id'],xy=xy,clipped=raw!=xy,votes=n,official_votes=other[key],word=word,ocr=token,points=a['points'])
def geometry(a,b):
    x,y=a['xy'],b['xy']
    def cen(u):return ((u[0]+u[2])/2,(u[1]+u[3])/2)
    def area(u):return (u[2]-u[0])*(u[3]-u[1])
    v=max(0,min(x[2],y[2])-max(x[0],y[0]))*max(0,min(x[3],y[3])-max(x[1],y[1]))
    d=math.dist(cen(x),cen(y));iou=v/(area(x)+area(y)-v)
    same=a['aid']==b['aid']
    ck((a['word']==b['word'])==same,'word identity mismatch')
    return dict(group='same'if same else 'near'if d<.30 else 'far',
                extreme='same'if same else 'near'if d<=.20 else 'far'if d>=.40 else 'middle',
                distance=d,iou=iou,areas=[area(x),area(y)])
def build():
    o,g,original,pool,c,rgb,dh,paths=source()
    prior=set(dh);prior_rgb=set(rgb);candidates=[];counter=Counter()
    for k in sorted(original&set(o['imgs'])):
        qs=sorted(g[k],key=lambda q:order('order',q['id']))
        match=[align(o,k,q)for q in qs]
        if None in match:continue
        counter['all_vote5_matched']+=1
        if k in pool:counter['eligible_vote5_matched']+=1
        if (None,) in match:continue
        counter['all_strict']+=1
        if k not in pool:continue
        category=geometry(*match);counter['eligible_'+category['group']]+=1
        candidates.append((k,qs,match,category))
    c.update(counter)
    kept=[];rejected=[]
    for k,qs,a,cat in sorted(candidates,key=lambda r:(r[3]['group']=='same',order('choose',r[0]))):
        if len(kept)==96:break
        raw=paths[qs[0]['original_image_sha256']].read_bytes()
        ck(all(H(raw)==q['original_image_sha256']for q in qs),'byte identity failed')
        pix,v,wh=hashes(raw);ck(wh==(qs[0]['width'],qs[0]['height']),'size mismatch')
        if pix in rgb or min((v^w).bit_count()for w in dh)<=2:
            rejected.append([H(k),cat['group']]);continue
        rgb.add(pix);dh.add(v)
        kept.append((k,qs,a,cat,v,pix,raw,wh))
    print(c,'rejected',rejected,'kept',len(kept),flush=True)
    ck(len(kept)==96,'not enough eligible images')
    kept.sort(key=lambda row:order('output',row[0]))
    idx=[];bb=[];meta=[];refs={};mem=io.BytesIO()
    with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_STORED)as z:
        for i,(k,qs,a,cat,v,pix,raw,wh)in enumerate(kept):
            h=H(raw);qids=['r8ocr:'+q['id'].split(':')[-1]for q in qs]
            idx.append(dict(id=str(i),sha=h,qs=[dict(id=key,q=q['question'])for key,q in zip(qids,qs)]))
            bb.append(dict(index=i,sha=h,boxes=[r['xy']for r in a]))
            refs.update({key:q['refs']for key,q in zip(qids,qs)})
            rec=dict(index=i,sha=h,source=k,rgb=pix,dhash64=v,wh=list(wh),qids=qids,
                aids=[r['aid']for r in a],votes=[r['votes']for r in a],official_votes=[r['official_votes']for r in a],
                own_cue=[contains(q['question'],r['word'])for r,q in zip(a,qs)],
                other_cue=[contains(q['question'],r['word'])for r,q in zip(a,qs[::-1])],
                cross_score=[score(r['ocr'],q['refs'])for r,q in zip(a,qs[::-1])],
                one_char=[len(r['word'])==1 for r in a],clipped=[r['clipped']for r in a],points=[r['points']for r in a],**cat)
            meta.append(rec);z.writestr(zipfile.ZipInfo(str(i)+'.jpg'),raw)
        z.writestr(zipfile.ZipInfo('index.json'),enc(idx))
    assert len(refs)==192 and len(set(r['sha']for r in idx))==96
    side=enc([dict(index=i,**r)for i,r in enumerate(idx)])
    c.update(min_internal_dhash=min((x[4]^y[4]).bit_count()for i,x in enumerate(kept) for y in kept[:i]),
             min_history_dhash=min((x[4]^d).bit_count()for x in kept for d in prior))
    lock=dict(seed=SEED,policy=POLICY_SHA,ocr=OCR_SHA,annotations=ANNOT_SHA,metric=METRIC_SHA,counts=c,rejected=rejected,
              zip=H(mem.getvalue()),side=H(side),boxes=H(enc(bb)),references=H(enc(refs)),rows=meta)
    write('alignment.local',enc(lock));write('ocr96.zip',mem.getvalue());write('ocr96.json',side);write('ocr_boxes.json',enc(bb))
    print('groups',Counter(x['group']for x in meta),Counter(x['extreme']for x in meta),'historic distances',c['min_internal_dhash'],c['min_history_dhash'])
    for name in ('alignment.local','ocr96.zip','ocr96.json','ocr_boxes.json'):
        f=HERE/name;print(name,f.stat().st_size,H(f.read_bytes()))
if __name__=='__main__':build()

