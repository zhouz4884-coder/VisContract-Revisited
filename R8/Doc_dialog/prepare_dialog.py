"""R8 deterministic multi-question panel builder. No model output is read. Local-only."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from itertools import combinations
import importlib.util, hashlib, io, json, re, unicodedata, zipfile
HERE=Path(__file__).resolve().parent
V=HERE.parents[1]
SOURCE=V/'R7/Doc_new'
SEED='VisContract/R8/Doc_dialog/v1/20261228'
SPLITS={'cal12':(12,'r8cal:'),'dialog96':(96,'r8doc:')}
PROTOCOL='d3de1516531d59be91ecc785132af13a27df6401441d05952fa24e0a17f95a21'
def ck(ok,reason):
    if not ok:raise ValueError(reason)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(name,path,sha):
    ck(digest(path)==sha,'helper mismatch '+path.name)
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
previous=ref('_r8_previous',SOURCE/'prepare_new.py','a8158ef6076a0622df98f444d49d999184aada3a260eadcaccd249f890a98e32')
metric=ref('_r8_metric',V/'新文档样本/score_docnew.py','945483378bf9340d147988ef50b88a1eef8d8029fe45f9e9fd599cf437145b5c')
H,enc=previous.H,previous.enc
STOP=set("a an the and of this that here there for by on with as in from to it at are was were be does do did can who what is when why where which whose how many document documents page image shown according listed following name number".split())
def norm(s):
    return tuple(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold()))
def save(path,b):
    ck(path.parent==HERE,'output must be in Doc_dialog')
    if path.exists():ck(path.read_bytes()==b,'would change '+path.name)
    else:
        with path.open('xb') as f:f.write(b)
def jac(a,b):
    return len(a&b)/len(a|b) if a|b else 1.
def contains(a,b):
    return any(a[t:t+len(b)]==b for t in range(len(a)-len(b)+1))
def compatible(r,s):
    if not r['ok'] or not s['ok'] or r['words']==s['words']:return False
    if jac(set(r['words']),set(s['words']))>=.8:return False
    if r['refs']&s['refs']:return False
    for a,b in ((r,s),(s,r)):
        if any(contains(b['words'],answer) for answer in a['refs']):return False
        if any(metric.score(ref,b['answers'])>0 for ref in a['answers']):return False
    return True
def distinction(a,b):
    types=bool(a['types'] and b['types'] and a['types'].isdisjoint(b['types']))
    return types,jac(a['terms'],b['terms'])
def rankkey(*v):return H(SEED+'/'+'/'.join(map(str,v)))
def rawrows():
    ck(digest(HERE/'protocol.md')==PROTOCOL,'changed selection protocol')
    rs=previous.source().read(columns=previous.META+['question','question_types','answers']).to_pylist()
    ck(len(rs)==3289 and len(set(r['questionId']for r in rs))==3289,'wrong train03')
    for i,r in enumerate(rs):
        ck(r['data_split']=='train' and r['questionId'].isdigit(),'wrong split')
        words=norm(r['question']);answers=r['answers'] or []
        refs=set(norm(s)for s in answers if isinstance(s,str))
        r.update(row=i,words=words,refs=refs,types=set(r['question_types']or []),terms=set(words)-STOP,
                 ok=bool(words and answers and refs and () not in refs and all(isinstance(a,str)for a in answers)))
    return rs
def get_history():
    guards,images,hashes,rgb,proj,old,ids,pages=previous.history()
    ck(digest(previous.LOCK)=='5875f6f6aa84464938ed66d8c07a58c1c912e536ee7f33540aa28f3949e72511','R7 lock')
    ck(digest(previous.ZIP)=='4b82a4e97bdbff20f6a781574fe7e60a0208193f61dcadc542dc72a1f58b173c','R7 images')
    r7=json.loads(previous.LOCK.read_bytes())['selected']
    guards['R7']={v['parent']for v in r7}
    for v in r7:
        for k in ('parent','sha','rgb','dhash64','docId'):old[k].add(v[k])
        old['q'].add(v['qid'].split(':')[-1])
    ck(all(len(s)==480 for s in old.values()),'old panels not unique')
    images.update(old['sha']);hashes.update(old['dhash64']);rgb.update(old['rgb'])
    ids.update(old['q']);pages.update(old['docId'])
    questions=set()
    for f in [*(V/v for v in previous.INPUTS),previous.ZIP]:
        with zipfile.ZipFile(f)as z:
            questions.update(norm(q['q']) for rec in json.loads(z.read('index.json')) for q in rec['qs'])
    return guards,images,hashes,rgb,old,ids,pages,questions
def candidate_table():
    guards,images,hashes,rgb,old,ids,pages,questions=get_history()
    ck(H(enc({k:H(enc(sorted(v))) for k,v in guards.items() if k!='R7'}))==H(enc(json.loads(previous.LOCK.read_bytes())['guards'])),'guards changed')
    blocked=set.union(*guards.values());g=defaultdict(lambda:defaultdict(list))
    allparents=set()
    for r in rawrows():
        p=H(r['ucsf_document_id']);allparents.add(p)
        if p in blocked or r['docId'] in pages or r['questionId'] in ids:continue
        g[p][(r['docId'],r['ucsf_document_page_no'])].append(r)
    order=sorted(g,key=lambda p:rankkey('parent',p))
    ck(len(allparents)==473 and len(g)==307,'parent guard set changed')
    hist=Counter(max(map(len,pm.values())) for pm in g.values())
    agg=dict(raw_parents=len(allparents),eligible_parents=len(g),pages=sum(map(len,g.values())),
             questions=sum(len(z)for pm in g.values() for z in pm.values()),
             two_or_more=sum(n for k,n in hist.items() if k>=2),
             three_or_more=sum(n for k,n in hist.items() if k>=3),
             source_order=H(enc(order)),prior_dhash=H(enc(sorted(hashes))),old_questions=len(questions))
    candidates=[]
    for rank,p in enumerate(order,1):
        bypage=[]
        for doc,page in sorted(g[p],key=lambda z:rankkey('page',p,*z)):
            group=sorted(g[p][doc,page],key=lambda r:rankkey('question',r['questionId']))
            group=[r for r in group if r['ok'] and r['words']not in questions]
            if len(group)<2:continue
            match={(a['row'],b['row']) for a,b in combinations(group,2)if compatible(a,b)}
            if not match:continue
            edge=match|{(j,i)for i,j in match}
            page_data=dict(parent=p,rank=rank,docId=doc,page=page,rows=group,edge=edge)
            bypage.append(page_data)
        if bypage:candidates.append(bypage)
    agg['eligible_pair_parents']=len(candidates)
    imgrows={a['rows'][0]['row']for pages0 in candidates for a in pages0}
    pf=previous.source()
    # Only one image per candidate page is needed for screening, before explicit cross-row verification.
    image_fields={}
    for i,r in previous.phase.read_rows(pf,imgrows,['image']):
        image_fields[i]=previous.image_info(r['image']['bytes'])
    for pgs in candidates:
        for a in pgs:a['im']=image_fields[a['rows'][0]['row']]
    state=dict(images=images,hashes=hashes,rgb=rgb,ids=ids,pages=pages,questions=questions,parents=blocked)
    return state,candidates,agg,old
def skip(a,s):
    h=a['im'];d=h['dhash64']
    if a['parent'] in s['parents']or a['docId']in s['pages']:return 'identity'
    if h['sha']in s['images']or h['rgb'] in s['rgb']:return 'image'
    if any((d^x).bit_count()<=2 for x in s['hashes']):return 'dhash'
    return None
def choose(a,s,reserve=False):
    eligible=[r for r in a['rows'] if r['words']not in s['questions']and r['questionId']not in s['ids']]
    e=a['edge']
    def ok(i,j):return (i['row'],j['row']) in e
    ans=[]
    for i,j in combinations(eligible,2):
        if not ok(i,j):continue
        third=[z for z in eligible if ok(i,z)and ok(j,z)]
        if not reserve:
            if not third:return [i,j]
            def quality(z):
                dis,sim=distinction(i,z)
                return (not dis,sim)
            return [i,j,min(third,key=quality)]
        ans.append((3,1.,[i,j]))
        for z in third:
            dis,sim=distinction(i,z)
            grade=0 if dis and sim<=.25 else 1 if sim<=.25 else 2
            ans.append((grade,sim,[i,j,z]))
    if not ans:return None
    return min(ans,key=lambda x:x[:2]) if reserve else ans[0][2]
def accept(a,s,pair,order,prefix):
    im=a['im']
    ck(skip(a,s)is None,'invalid repeat')
    s['images'].add(im['sha']);s['hashes'].add(im['dhash64']);s['rgb'].add(im['rgb'])
    s['parents'].add(a['parent']);s['pages'].add(a['docId'])
    for r in pair:
        ck(r['words']not in s['questions']and r['questionId']not in s['ids'],'duplicate question')
        s['questions'].add(r['words']);s['ids'].add(r['questionId'])
    rows=[r['row'] for r in pair]
    v={k:a[k]for k in ('parent','docId','rank','page')}
    v.update(index=order,rows=rows,qid=[prefix+r['questionId'] for r in pair],**im)
    v['q12_types_disjoint'],v['q12_jaccard']=distinction(pair[0],pair[1])
    if len(pair)==3:v['q13_types_disjoint'],v['q13_jaccard']=distinction(pair[0],pair[2])
    return v

def verify_members(groups):
    flat=[x for w in groups.values()for x in w]
    keys=['parent','docId','sha','rgb','dhash64']
    ck(all(len({v[k]for v in flat})==len(flat)for k in keys),'overlap between page identities')
    rows=[i for r in flat for i in r['rows']]
    ck(len(set(rows))==len(rows),'overlap in raw positions')
    byrow={i:v for v in flat for i in v['rows']}
    # Reading each retained row independently checks that its image is exactly the locked page.
    im_hashes={}
    for i,r in previous.phase.read_rows(previous.source(),set(rows),['image']):
        b=r['image']['bytes'];ck(H(b)==byrow[i]['sha'],'different image on same page')
        im_hashes.setdefault(byrow[i]['sha'],b)
    ck(len(im_hashes)==len(flat),'missing images')
    return im_hashes
def minima(a,b=None):
    return min(((x['dhash64']^y).bit_count() for x in a for y in (b if b is not None else [z['dhash64'] for z in a if z!=x])),default=None)
def plan():
    state,can,agg,old=candidate_table()
    start_hashes=set(state['hashes'])
    print('eligible pool',agg,flush=True)
    chosen={name:[] for name in SPLITS};reasons=Counter();end=0
    for idx,pgs in enumerate(can):
        if len(chosen['dialog96'])==96:break
        end=idx+1
        for a in pgs:
            why=skip(a,state)
            if why:reasons[why]+=1;continue
            z=choose(a,state)
            if z is None:reasons['used_question']+=1;continue
            name='cal12' if len(chosen['cal12'])<12 else 'dialog96'
            chosen[name].append(accept(a,state,z,len(chosen[name]),SPLITS[name][1]))
            break
    ck(all(len(chosen[k])==v[0]for k,v in SPLITS.items()),'insufficient fresh parents')
    main=[*chosen['cal12'],*chosen['dialog96']]
    print('main',[(k,len(w),sum(len(x['rows'])==3 for x in w))for k,w in chosen.items()],flush=True)
    # Disjoint spare candidates. Pick each parent's first usable page. Resolve conflicts again before acceptance.
    def best(pgs):
        for a in pgs:
            if skip(a,state):continue
            r=choose(a,state,True)
            if r:return r[0],a,r[2]
        return None
    available=[]
    for pgs in can[end:]:
        cand=best(pgs)
        if cand:available.append((cand[0],pgs))
    available.sort(key=lambda x:(x[0],x[1][0]['rank']))
    backup=[]
    for tier in range(4):
        for init,pgs in available:
            if len(backup)>=96:break
            candidate=best(pgs)
            if candidate is None or candidate[0]!=tier:continue
            level,a,pair=candidate
            r=accept(a,state,pair,len(backup),'r8hold:')
            r['tier']=level;backup.append(r)
    agg.update(main_rejections=dict(reasons),prior480_dhash=minima(main,old['dhash64']),
               historical_dhash=minima(main,start_hashes),within_main_dhash=minima(main),
               test_cal_dhash=minima(chosen['dialog96'],[x['dhash64']for x in chosen['cal12']]),
               prior480_overlap={k:len({x[k]for x in main}&old[k])for k in ('parent','docId','sha','rgb','dhash64')},
               extra_candidate_pool=dict(Counter(x for x,_ in available)),
               backup_tiers=dict(Counter(x['tier']for x in backup)),
               reserve_to_main_dhash=minima(backup,[x['dhash64']for x in main]),
               all_new_dhash=minima(main+backup))
    for name,w in chosen.items():
        q3=[x for x in w if len(x['rows'])==3]
        agg[name]=dict(n=len(w),extra=len(q3),q12_distinct_type=sum(x['q12_types_disjoint'] for x in w),
                       q13_distinct_type=sum(x['q13_types_disjoint'] for x in q3),
                       q13_low_overlap=sum(x['q13_jaccard']<=.25 for x in q3))
    print('guards',agg,flush=True)
    rec=dict(seed=SEED,protocol=PROTOCOL,rev=previous.REV,source=previous.SHA,counts=agg,main=chosen)
    return rec,backup
def export():
    rec,spare=plan();groups=rec['main']
    by_sha=verify_members(dict(**groups,reserve=spare))
    save(HERE/'selection.lock',enc(rec))
    save(HERE/'reserve.lock',enc(dict(main=H(enc(rec)),candidates=spare)))
    table=rawrows();manifest={}
    for name,pages in groups.items():
        mem=io.BytesIO();idx=[];side=[];extra=[]
        with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_STORED)as z:
            for i,x in enumerate(pages):
                qs=[dict(id=name_id,q=table[row]['question'])for row,name_id in zip(x['rows'],x['qid'],strict=True)]
                item=dict(id=str(i),sha=x['sha'],qs=qs[:2])
                idx.append(item);side.append(dict(index=i,**item))
                if len(qs)==3:extra.append(dict(index=i,id=str(i),sha=x['sha'],qs=qs[2:]))
                z.writestr(zipfile.ZipInfo(f'{i}.jpg'),by_sha[x['sha']])
            z.writestr(zipfile.ZipInfo('index.json'),enc(idx))
        refs={q:table[row]['answers']for x in pages for row,q in zip(x['rows'],x['qid'],strict=True)}
        save(HERE/(name+'.zip'),mem.getvalue());save(HERE/(name+'.json'),enc(side))
        save(HERE/(name+'.third.json'),enc(extra))
        manifest[name]={'zip':H(mem.getvalue()),'json':H(enc(side)),'third':H(enc(extra)),'references':H(enc(refs))}
    manifest.update(lock=digest(HERE/'selection.lock'),reserve=digest(HERE/'reserve.lock'),builder=digest(Path(__file__)))
    save(HERE/'local.manifest',enc(manifest))
    print('manifest',digest(HERE/'local.manifest'),flush=True)
if __name__=='__main__':export()

