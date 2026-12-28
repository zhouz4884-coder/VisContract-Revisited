"""Local question-level DocVQA ANLS and exact scoring, no model invocation."""
from pathlib import Path
from functools import lru_cache
from statistics import mean
import hashlib,importlib.util,sys,json,argparse,zipfile
HERE=Path(__file__).resolve().parent
ZIP=HERE/"doc_phase96.zip"
INPUTS=HERE/"doc_phase96.json"
REFS=HERE/"doc_phase96.labels.json"
LOCK=HERE/"doc_phase96.lock.json"
SHA_ZIP="83605dea573ea3ddc802211f6e922d7c5e24896acc99bcdb4ea11e02580212aa"
SHA_Q="1bf9d050d55cb70fc858c63a1eaa5467f29c3bcfa2edc1c33d7f945ac0f5ea4b"
SHA_LOCK="d35b47cff41e6245e3b015d702b9187bf63543c1e85d937999a5f6141b61c62a"
SHA_REFS="b62e8dee2cbb7dfa35dd12fc42a315409d9d1c48d39c92561f695b75ef46d1c3"
def check(ok,reason):
    if not ok:raise ValueError(reason)
def sha(b):return hashlib.sha256(b).hexdigest()
def module():
    p=HERE.parents[1]/"新文档样本/score_docnew.py"
    check(sha(p.read_bytes())=="945483378bf9340d147988ef50b88a1eef8d8029fe45f9e9fd599cf437145b5c","old scorer changed")
    spec=importlib.util.spec_from_file_location("_pinned_doc_score",p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
_m=module()
score=_m.score;exact=_m.exact;vendor_rawlen=_m.vendor_rawlen
load_preds=_m.load_preds
@lru_cache(None)
def index():
    check(sha(ZIP.read_bytes())==SHA_ZIP and sha(INPUTS.read_bytes())==SHA_Q and sha(LOCK.read_bytes())==SHA_LOCK,"wrong panel")
    with zipfile.ZipFile(ZIP)as z: idx=json.loads(z.read("index.json"))
    data=json.loads(INPUTS.read_bytes())
    ordered=json.loads(LOCK.read_bytes())['selected']
    check(data==[dict(index=i,**x) for i,x in enumerate(idx)],"ZIP/sidecar differ")
    check(len(idx)==len(ordered)==96 and len({x['parent'] for x in ordered})==96,"wrong panel size")
    for i,(x,y) in enumerate(zip(idx,ordered)):
        check(x['id']==str(i) and x['sha']==y['sha'] and len(x['qs'])==1 and x['qs'][0]['id']==y['qid'],"identity mismatch")
    return idx
def ids():return [r['qs'][0]['id']for r in index()]
def export_labels():
    import prepare_phase as p
    panel=ids()
    chosen={x['row']:x for x in json.loads(LOCK.read_bytes())['selected']}
    out={}
    for k,r in p.read_rows(p.source(),chosen,['questionId','answers','docId','ucsf_document_id']):
        z=chosen[k]
        check(z['qid']=="docphase:"+str(r['questionId']) and z['docId']==r['docId'] and p.H(r['ucsf_document_id'])==z['parent'],'label identity')
        refs=r['answers']
        check(isinstance(refs,list) and refs and all(isinstance(x,str) for x in refs),'empty or malformed reference')
        out[z['qid']]=refs
    check(set(panel)==set(out) and len(out)==96,"missing labels")
    raw=(json.dumps({q:out[q]for q in panel},ensure_ascii=False,separators=(',',':'))+'\n').encode()
    check(sha(raw)==SHA_REFS,'changed references')
    p.save(REFS.name,raw)
    print("labels",len(panel),len(raw),sha(raw))
@lru_cache(None)
def labels():
    raw=REFS.read_bytes()
    check(sha(raw)==SHA_REFS,'reference file changed')
    d=json.loads(raw)
    check(list(d)==ids(),"wrong references")
    return d
def score_id(key,text):return score(text,labels()[key])
def exact_id(key,text):return exact(text,labels()[key])
def evaluate(predictions):
    check(set(predictions)==set(ids()),'missing or extra question')
    pages={x['id']:score_id(x['qs'][0]['id'],predictions[x['qs'][0]['id']]) for x in index()}
    return dict(n_images=len(pages),n_questions=len(pages),mean=mean(pages.values()),
        exact=mean(exact_id(k,v) for k,v in predictions.items()),per_image=pages)
if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument('--labels',action='store_true')
    cli.add_argument('--pred',type=Path,help='JSONL with id and pred')
    args=cli.parse_args()
    if args.labels:export_labels()
    if args.pred:print(json.dumps(evaluate(load_preds(args.pred)),ensure_ascii=False))
    if not args.pred and not args.labels:cli.error("use --labels or --pred")
