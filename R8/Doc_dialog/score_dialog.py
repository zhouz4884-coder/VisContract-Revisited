"""Local only. No answer file is written. Score R8 unaltered DocVQA questions in [0,1]."""
import argparse, hashlib, importlib.util, json, statistics, zipfile
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
def need(v,reason):
    if not v:raise ValueError(reason)
def read(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
need(h(HERE/'local.manifest')=='82198b11405802adc69d74b0f232390ec468a50fc3556ec8890462c756b7106a','manifest changed')
M=read(HERE/'local.manifest')
need(h(HERE/'prepare_dialog.py')==M['builder'],'builder changed')
spec=importlib.util.spec_from_file_location('_r8_dialog_local',HERE/'prepare_dialog.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
need(h(HERE/'selection.lock')==M['lock'] and h(HERE/'protocol.md')==builder.PROTOCOL,'selection changed')
META=read(HERE/'selection.lock')
metric=builder.metric

@lru_cache(None)
def panel(split='dialog96'):
    expected,prefix=builder.SPLITS[split];guard=M[split]
    zf=HERE/(split+'.zip');side=HERE/(split+'.json');extra=HERE/(split+'.third.json')
    need((h(zf),h(side),h(extra))==(guard['zip'],guard['json'],guard['third']),'input changed')
    chosen=META['main'][split];third=read(extra)
    ex={x['index']:x for x in third}
    need(len(ex)==len(third)==sum(len(v['rows'])==3 for v in chosen),'wrong third-question coverage')
    pages=[]
    with zipfile.ZipFile(zf)as z:
        need(z.namelist()==[f'{i}.jpg' for i in range(expected)]+['index.json'] and z.testzip() is None,'invalid ZIP')
        need(not z.comment and all(not a.comment and not a.extra and a.compress_type==zipfile.ZIP_STORED for a in z.infolist()),'noncanonical ZIP')
        idx=json.loads(z.read('index.json'))
        need(read(side)==[dict(index=i,**x)for i,x in enumerate(idx)] and len(idx)==len(chosen)==expected,'ordering mismatch')
        for i,(item,row) in enumerate(zip(idx,chosen)):
            need(set(item)=={'id','sha','qs'} and len(item['qs'])==2 and row['index']==i and item['id']==str(i),'invalid item')
            need(builder.H(z.read(str(i)+'.jpg'))==item['sha']==row['sha'],'image mismatch')
            more=[]
            if len(row['rows'])==3:
                y=ex[i];need(set(y)=={'index','id','sha','qs'} and y['id']==item['id']and y['sha']==item['sha'] and len(y['qs'])==1,'wrong third question')
                more=y['qs']
            qs=item['qs']+more
            need(all(set(q)=={'id','q'} and isinstance(q['q'],str) and q['q'].strip() and q['id'].startswith(prefix)for q in qs),'invalid question')
            need([q['id']for q in qs]==row['qid'],'wrong question order')
            pages.append(dict(index=i,id=str(i),sha=item['sha'],qs=qs))
    return pages
def ids(split='dialog96',include_third=False):
    return [q['id']for page in panel(split)for q in page['qs'][:3 if include_third else 2]]
@lru_cache(None)
def _references(split):
    # Read only the requested split from the pinned public Parquet. Do not emit reference text.
    chosen=META['main'][split];entries=panel(split)
    pos={rid:(row,j) for row in chosen for j,rid in enumerate(row['rows'])}
    refs={}
    for rid,record in builder.previous.phase.read_rows(builder.previous.source(),pos,
                ['ucsf_document_id','docId','questionId','question','answers','data_split']):
        row,j=pos[rid];val=entries[row['index']]['qs'][j]
        need(record['data_split']=='train' and row['docId']==record['docId'] and
             row['parent']==builder.H(record['ucsf_document_id']),'wrong parent')
        key=builder.SPLITS[split][1]+record['questionId']
        need(key==val['id'] and record['question']==val['q'],'question mismatch')
        need(key not in refs and isinstance(record['answers'],list) and all(isinstance(v,str) and v.strip() for v in record['answers']),'bad reference')
        refs[key]=record['answers']
    need(set(refs)==set(ids(split,True)) and builder.H(builder.enc(refs))==M[split]['references'],'wrong reference mapping')
    return refs
def _answer(key):
    for split,(_,prefix) in builder.SPLITS.items():
        if key.startswith(prefix):return _references(split)[key]
    raise KeyError(key)
def score_id(key,text):
    """DocVQA ANLS in [0,1], threshold strictly >0.5, with existing R5–R7 normalization."""
    return metric.score(text,_answer(key))
def exact_id(key,text):
    return metric.exact(text,_answer(key))
def evaluate(predictions,split='dialog96'):
    """Main two questions per page. All per-question scores are grouped by page before averaging."""
    need(set(predictions)==set(ids(split)),'expected exactly two primary predictions per page')
    v=[];correct=[]
    for page in panel(split):
        keys=[x['id'] for x in page['qs'][:2]]
        v.append([score_id(k,predictions[k]) for k in keys])
        correct.append(all(exact_id(k,predictions[k]) for k in keys))
    return dict(pages=len(v),questions=2*len(v),mean=statistics.mean(map(statistics.mean,v)),
                q1=statistics.mean(q[0]for q in v),q2=statistics.mean(q[1]for q in v),
                mean_page_min=statistics.mean(map(min,v)),both_exact=statistics.mean(correct),per_image=v)
def verify(replay=False):
    need(h(HERE/'reserve.lock')==M['reserve'],'reserved identities changed')
    reserve=read(HERE/'reserve.lock')
    need(reserve['main']==M['lock'],'reserve link')
    combined=[v for pages in META['main'].values()for v in pages]+reserve['candidates']
    for k in ('parent','sha','docId','rgb','dhash64'):
        need(len({x[k]for x in combined})==len(combined),'collision '+k)
    need(builder.minima(combined)>2,'near duplicate in panels')
    seen=set();all_questions=set()
    for split in builder.SPLITS:
        refs=_references(split);main=ids(split);full=ids(split,True)
        need(len(main)==len(set(main))==builder.SPLITS[split][0]*2,'wrong count')
        for page in panel(split):
            for i,u in enumerate(page['qs']):
                key=u['id'];words=builder.norm(u['q'])
                need(words not in all_questions and key not in seen,'repeat')
                all_questions.add(words);seen.add(key)
                need(score_id(key,refs[key][0])==1 and exact_id(key,refs[key][0])==1,'self match failed')
                for w in page['qs'][:i]:
                    left=refs[key];right=refs[w['id']]
                    need(all(metric.score(y,left)==0 for y in right) and all(metric.score(y,right)==0 for y in left),'direct answer transfer')
                    need(not any(builder.contains(builder.norm(w['q']),builder.norm(y)) for y in left),'cue in question')
                    need(not any(builder.contains(words,builder.norm(y)) for y in right),'cue in question')
        out=evaluate({k:refs[k][0]for k in main},split)
        need(out['mean']==out['mean_page_min']==out['both_exact']==1,'wrong aggregation')
        print(split,'verified pages',len(panel(split)),'primary questions',len(main),'optional',len(full)-len(main),flush=True)
    need(metric.score('ab',['ac'])==0 and metric.score('  a b',['A  B'])==1,'ANLS compatibility')
    if replay:
        rec,backup=builder.plan()
        need(builder.enc(rec)==(HERE/'selection.lock').read_bytes(),'selection drift')
        need(builder.enc(backup)==builder.enc(reserve['candidates']),'reserve drift')
        builder.verify_members(dict(**rec['main'],reserve=backup))
        print('Complete deterministic membership replay passed.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    m=ap.add_mutually_exclusive_group(required=True)
    m.add_argument('--verify',action='store_true')
    m.add_argument('--replay',action='store_true')
    m.add_argument('--pred',type=Path)
    ap.add_argument('--split',choices=list(builder.SPLITS),default='dialog96')
    args=ap.parse_args()
    if args.verify or args.replay:verify(args.replay)
    else:
        y={}
        for line in args.pred.read_text(encoding='utf8').splitlines():
            q=json.loads(line);key=q['id'];need(key not in y and isinstance(q['pred'],str),'invalid input');y[key]=q['pred']
        print(json.dumps({k:v for k,v in evaluate(y,args.split).items()if k!='per_image'},ensure_ascii=False))

