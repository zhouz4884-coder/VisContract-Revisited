"""Materialize the already locked reserve. Do not change membership or question order."""
import importlib.util, hashlib, io, json, zipfile
from pathlib import Path
from functools import lru_cache
from statistics import mean
HERE=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok:raise ValueError(msg)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def obj(path):return json.loads(path.read_bytes())
check(digest(HERE/'prepare_dialog.py')=='12e5cf4ce3f41c5f9da20d0bbb09084220bcb5951313aabd19a9e011923ad006','builder changed')
spec=importlib.util.spec_from_file_location('_r8_dialog_frozen',HERE/'prepare_dialog.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
check(digest(HERE/'reserve.lock')=='f679549f2f816d0da4772e985f0c3ef312cd4efbe394ba73e53d0a1d4597b081','reserve drift')
check(digest(HERE/'selection.lock')==obj(HERE/'reserve.lock')['main']=='7555fe978a46adbb916ce05b18e30bcddfca648d1e25098092be661c9769aef3','main drift')
ROWS=obj(HERE/'reserve.lock')['candidates']
PREFIX='r8reserve:'
ZIP=HERE/'reserve96.zip';SIDE=HERE/'reserve96.json'
def qid(v):
    check(v.startswith('r8hold:') and v[7:].isdigit(),'old ID')
    return PREFIX+v[7:]
def positions():
    check(len(ROWS)==96,'wrong size')
    loc={}
    for i,x in enumerate(ROWS):
        check(i==x['index'] and len(x['rows'])>=2 and len(x['qid'])==len(x['rows']),'wrong reserve order')
        for j,k in enumerate(x['rows'][:2]):
            check(k not in loc,'repeated raw row')
            loc[k]=(i,j,qid(x['qid'][j]))
    check(len(loc)==192,'missing question')
    return loc
def export():
    loc=positions();idx=[];mem=io.BytesIO()
    rows=dict(p.previous.phase.read_rows(p.previous.source(),loc,p.previous.META+['question','image']))
    with zipfile.ZipFile(mem,'w',compression=zipfile.ZIP_STORED)as z:
        for i,x in enumerate(ROWS):
            q=[];image=None
            for k in x['rows'][:2]:
                rec=rows[k];img=rec['image']['bytes']
                check(loc[k][2]==PREFIX+rec['questionId'] and rec['docId']==x['docId'] and p.H(rec['ucsf_document_id'])==x['parent'],'identity')
                check(p.H(img)==x['sha'] and (image is None or img==image),'image mismatch')
                image=img
                q.append(dict(id=loc[k][2],q=rec['question']))
            idx.append(dict(id=str(i),sha=x['sha'],qs=q))
            z.writestr(zipfile.ZipInfo(str(i)+'.jpg'),image)
        z.writestr(zipfile.ZipInfo('index.json'),p.enc(idx))
    p.save(ZIP,mem.getvalue());p.save(SIDE,p.enc([dict(index=i,**r)for i,r in enumerate(idx)]))
    for path in [ZIP,SIDE]:print(path.name,path.stat().st_size,digest(path))
    refs={loc[i][2]:r['answers']for i,r in p.previous.phase.read_rows(p.previous.source(),loc,['answers'])}
    print('ref SHA',p.H(p.enc(refs)))
ZIP_SHA='405e317d4e36695e9db7dbeef1da00a654713925ed3c97b216259b01133016b2'
JSON_SHA='4ce6526b55434c72cb259b70123d994287dc0c3991477a743bef3fd0dccd6cc8'
REF_SHA='7193b522dd7d6a26121b2d75d62d74570ba1509f0a42382edd9f92353ac55a15'
@lru_cache(None)
def index():
    check(digest(ZIP)==ZIP_SHA and digest(SIDE)==JSON_SHA,'input changed')
    with zipfile.ZipFile(ZIP) as z:
        check(z.namelist()==[f'{i}.jpg'for i in range(96)]+['index.json'] and z.testzip() is None and not z.comment,'bad ZIP')
        check(all(f.compress_type==0 and not f.extra and not f.comment for f in z.infolist()),'unexpected ZIP metadata')
        idx=json.loads(z.read('index.json'))
        check(len(idx)==96 and obj(SIDE)==[dict(index=i,**v)for i,v in enumerate(idx)],'ordering changed')
        for i,(r,x)in enumerate(zip(idx,ROWS,strict=True)):
            check(set(r)=={'id','qs','sha'} and len(r['qs'])==2 and str(i)==r['id'],'bad row')
            check(r['sha']==x['sha']==p.H(z.read(f'{i}.jpg')),'wrong image')
            check(all(set(q)=={'id','q'} and q['q'].strip() for q in r['qs']),'bad question')
            check([q['id']for q in r['qs']]==[qid(a)for a in x['qid'][:2]],'changed qid')
    return idx
def ids():return [q['id']for row in index()for q in row['qs']]
@lru_cache(None)
def _references():
    loc=positions();refs={}
    for i,r in p.previous.phase.read_rows(p.previous.source(),loc,['answers','question']+p.previous.META):
        j,k,uid=loc[i];identity=ROWS[j]
        check(PREFIX+r['questionId']==uid and index()[j]['qs'][k]['q']==r['question'],'question mismatch')
        check(p.H(r['ucsf_document_id'])==identity['parent'] and r['docId']==identity['docId'],'source identity mismatch')
        refs[uid]=r['answers']
    check(set(refs)==set(ids()) and p.H(p.enc(refs))==REF_SHA,'reference mapping changed')
    return refs
def score_id(key,text):
    if not key.startswith(PREFIX):raise KeyError(key)
    return p.metric.score(text,_references()[key])
def exact_id(key,text):
    if not key.startswith(PREFIX):raise KeyError(key)
    return p.metric.exact(text,_references()[key])
def evaluate(predictions):
    check(set(predictions)==set(ids()),'missing or extra questions')
    pairs=[];correct=[]
    for r in index():
        keys=[q['id'] for q in r['qs']]
        pairs.append([score_id(k,predictions[k]) for k in keys])
        correct.append(all(exact_id(k,predictions[k])for k in keys))
    return dict(pages=len(pairs),questions=2*len(pairs),mean=mean(map(mean,pairs)),
                q1=mean(x[0]for x in pairs),q2=mean(x[1]for x in pairs),mean_page_min=mean(map(min,pairs)),
                both_exact=mean(correct),per_image=pairs)
def verify(deep=False):
    guards=obj(HERE/'selection.lock')['main']
    panel=[x for z in guards.values()for x in z]
    pool=ROWS+panel
    for field in ('sha','rgb','parent','docId','dhash64'):
        check(len({v[field]for v in pool})==204,'duplicate '+field)
    seen={v.split(':')[-1]for x in panel for v in x['qid']}
    oldqs=set()
    for name in ('cal12','cal12.third','dialog96','dialog96.third'):
        oldqs.update(p.norm(q['q'])for item in obj(HERE/(name+'.json')) for q in item['qs'])
    check(p.minima(pool)>2,'near duplicate')
    if deep:
        rec,spare=p.plan()
        check(p.enc(spare)==p.enc(ROWS) and p.enc(rec)==(HERE/'selection.lock').read_bytes(),'new selection differs')
        p.verify_members(dict(**rec['main'],reserve=ROWS))
        # Independently bind all selected parents and image digests to the five previous archives.
        for path in [*(p.V/x for x in p.previous.INPUTS),p.previous.ZIP]:
            with zipfile.ZipFile(path) as z:
                for item in json.loads(z.read('index.json')):
                    q=item['qs'][0]
                    seen.add(q['id'].split(':')[-1]);oldqs.add(p.norm(q['q']))
        _,_,_,_,old,_,_,_=p.get_history()
        for field in ('sha','rgb','parent','docId','dhash64'):
            check(not old[field]&{v[field]for v in ROWS},'prior duplicate '+field)
        print('checked prior 480 plus 108, minimum distances',p.minima(ROWS,old['dhash64']),
              p.minima(ROWS,[x['dhash64']for x in panel]),p.minima(ROWS),flush=True)
    refs=_references()
    for row in index():
        a,b=row['qs']
        for q,r in [(a,b),(b,a)]:
            key=q['id'];num=key.split(':')[-1];words=p.norm(q['q'])
            check(words and words not in oldqs and num not in seen,'question repeated')
            oldqs.add(words);seen.add(num)
            check(score_id(key,refs[key][0])==1,'metric identity')
            check(all(score_id(r['id'],v)==0 and not p.contains(p.norm(r['q']),p.norm(v)) for v in refs[key]),'transferable reference')
    ev=evaluate({k:v[0]for k,v in refs.items()})
    check(ev['mean']==ev['both_exact']==ev['mean_page_min']==1,'invalid aggregate')
    print('96 reserve pages, 192 primary questions and offline metric verified.')
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--export',action='store_true')
    g.add_argument('--verify',action='store_true')
    g.add_argument('--replay',action='store_true')
    g.add_argument('--pred',type=Path)
    args=ap.parse_args()
    if args.export:export();verify()
    elif not args.pred:verify(args.replay)
    else:
        d={}
        for line in args.pred.read_text(encoding='utf8').splitlines():
            v=json.loads(line);check(v['id']not in d and isinstance(v['pred'],str),'invalid prediction')
            d[v['id']]=v['pred']
        print(json.dumps({k:v for k,v in evaluate(d).items() if k!='per_image'},ensure_ascii=False))


