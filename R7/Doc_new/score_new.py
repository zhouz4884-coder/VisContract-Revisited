"""Offline DocVQA R7 scoring. References are fetched only from the pinned local shard."""
import argparse, hashlib, importlib.util, io, json, statistics, zipfile
from functools import lru_cache
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent
def require(ok,message):
    if not ok:raise ValueError(message)
def helper(name,path,digest):
    require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,'unexpected helper '+path.name)
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

p=helper('_r7_doc_new',HERE/'prepare_new.py','a8158ef6076a0622df98f444d49d999184aada3a260eadcaccd249f890a98e32')
metric=helper('_r7_doc_metric',HERE.parents[1]/'新文档样本/score_docnew.py','945483378bf9340d147988ef50b88a1eef8d8029fe45f9e9fd599cf437145b5c')
ZIP_SHA='4b82a4e97bdbff20f6a781574fe7e60a0208193f61dcadc542dc72a1f58b173c'
INPUT_SHA='e5bd8cfb4a86dba7722480e0268d599901445317e0a64f02e1a9773f047992e2'
LOCK_SHA='5875f6f6aa84464938ed66d8c07a58c1c912e536ee7f33540aa28f3949e72511'
REF_SHA='d000449d454fec36aea0d5341ebfb112f7201a10ba7552eb3e056ddb8d83ff42'
@lru_cache(None)
def membership():
    require(p.digest(p.LOCK)==LOCK_SHA,'selection lock changed')
    return json.loads(p.LOCK.read_bytes())['selected']
@lru_cache(None)
def index():
    chosen=membership()
    require(p.digest(p.SIDE)==INPUT_SHA and p.digest(p.ZIP)==ZIP_SHA,'input panel changed')
    with zipfile.ZipFile(p.ZIP) as z:
        expected=[f'{i}.jpg' for i in range(96)]+['index.json']
        require(z.namelist()==expected and z.testzip() is None and not z.comment,'invalid archive')
        require(all(v.compress_type==zipfile.ZIP_STORED and not v.extra and not v.comment for v in z.infolist()),'non-canonical ZIP entries')
        idx=json.loads(z.read('index.json'))
        require(len(idx)==len(chosen)==96,'wrong panel length')
        for i,(r,c) in enumerate(zip(idx,chosen)):
            require(set(r)=={'id','qs','sha'} and r['id']==str(i)==str(c['index']),'bad identity')
            require(r['sha']==c['sha']==p.H(z.read(f'{i}.jpg')),'wrong image')
            require(len(r['qs'])==1 and set(r['qs'][0])=={'id','q'},'unexpected fields')
            require(r['qs'][0]['id']==c['qid'] and c['qid'].startswith('r7doc:') and bool(r['qs'][0]['q'].strip()),'invalid question')
    require(json.loads(p.SIDE.read_bytes())==[dict(index=i,**v)for i,v in enumerate(idx)],'sidecar mismatch')
    require(all(len({c[k] for c in chosen})==96 for k in ('parent','docId','qid','sha','rgb','dhash64')),'duplicate records')
    return idx
def ids():
    return [v['qs'][0]['id'] for v in index()]
@lru_cache(None)
def _references():
    order=ids(); chosen={v['row']:v for v in membership()};answer={}
    for i,r in p.phase.read_rows(p.source(),chosen,['answers','questionId','question','ucsf_document_id','docId']):
        x=chosen[i];q='r7doc:'+str(r['questionId'])
        require(q==x['qid'] and r['docId']==x['docId'] and p.H(r['ucsf_document_id'])==x['parent'],'reference mismatch')
        require(r['question']==index()[x['index']]['qs'][0]['q'],'question binding changed')
        values=r['answers']
        require(isinstance(values,list) and values and all(isinstance(s,str)for s in values),'invalid reference')
        answer[q]=values
    require(set(answer)==set(order) and p.H(p.enc(answer))==REF_SHA,'reference set changed')
    return answer
def score_id(key,text):
    """Same ANLS rule as R5/R6. A single score in [0,1]. Unknown IDs raise KeyError."""
    return metric.score(text,_references()[key])
def exact_id(key,text):
    return metric.exact(text,_references()[key])
def evaluate(predictions):
    order=ids()
    require(set(predictions)==set(order),'predictions must include every panel question exactly once')
    by_id={q:score_id(q,predictions[q]) for q in order}
    return dict(n_images=96,n_questions=96,mean=statistics.mean(by_id.values()),
                exact=statistics.mean(exact_id(q,predictions[q])for q in order),per_image={str(i):by_id[q]for i,q in enumerate(order)})
def verify():
    require(p.enc(p.plan())==p.LOCK.read_bytes(),'membership no longer reproducible')
    with zipfile.ZipFile(p.ZIP) as z:
        for row,x in zip(index(),membership()):
            b=z.read(row['id']+'.jpg')
            info=p.image_info(b)
            require(all(info[k]==x[k] for k in info),'image metadata mismatch')
            with Image.open(io.BytesIO(b)) as im:im.verify()
    refs=_references()
    require(all(score_id(q,v[0])==1 and exact_id(q,v[0])==1 for q,v in refs.items()),'self-test failed')
    require(metric.score('aa',['ab'])==0 and metric.score('Ab  C',['ab c'])==1,'ANLS threshold mismatch')
    require(evaluate({k:v[0]for k,v in refs.items()})['mean']==1,'aggregation failed')
    print('Verified all 96 independent parents, image/question bindings, local references and metric. No model outputs scored.')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    op=cli.add_mutually_exclusive_group(required=True)
    op.add_argument('--verify',action='store_true')
    op.add_argument('--pred',type=Path,help='JSONL with one id and pred per line')
    args=cli.parse_args()
    if args.verify:verify()
    else:
        pred={}
        for line in args.pred.read_text(encoding='utf8').splitlines():
            x=json.loads(line);q=x['id']
            require(q not in pred and isinstance(x['pred'],str),'duplicate or invalid prediction')
            pred[q]=x['pred']
        score=evaluate(pred)
        print(json.dumps({k:v for k,v in score.items() if k!='per_image'},ensure_ascii=False))

