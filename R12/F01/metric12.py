"""R12 offline scoring. No data access on import.

Only the two existing questions for each of the original 48 document parents
are eligible. No complete index, alternative dataset, image or third question
is parsed. This module is for the controlled environment only.
"""
import ast
import functools
import hashlib
import json
import math
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ALLOW='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
OFFLINE_LF='34f77fb182555911d5cc25a57371df81e3ded94c57ebdbfa0282fb5b99e680aa'
METRIC='945483378bf9340d147988ef50b88a1eef8d8029fe45f9e9fd599cf437145b5c'
PHASE_LF='aa9148035d681336572a4fd875023c8d673bafdb46d4f1b1b2628c817663b940'
SOURCE='新文档样本/score_docnew.py'
STOP={'B':(1,106,50),'E':(1,106,50),'N':(1,106),'M':(1,106),'Q':(151645,151643)}
FIELDS=('questionId','question','ucsf_document_id','answers')

def require(ok,msg):
    if not ok:raise ValueError(msg)

def H(raw):return hashlib.sha256(raw).hexdigest()

def is_digest(s):
    return isinstance(s,str) and re.fullmatch('[a-f0-9]{64}',s) is not None

def strict(p):
    require(p.resolve(strict=True)==p and p.is_file() and not p.is_symlink(),'unsupported source path')
    return p

def read(p):
    return strict(p).read_bytes()

def extract(path,name,sha,scope):
    # Only the named top-level function in an audited source is compiled, no imports.
    text=read(ROOT/path).replace(b'\r\n',b'\n')
    require(H(text)==sha,'unexpected helper revision '+name)
    funcs=[f for f in ast.parse(text.decode('utf8')).body if isinstance(f,ast.FunctionDef) and f.name==name]
    require(len(funcs)==1,'helper identity')
    exec(compile(ast.Module(body=funcs,type_ignores=[]),name,'exec'),scope)
    return scope[name]

def original():
    if not __debug__:raise RuntimeError('run offline grading without -O')
    raw=read(ROOT/SOURCE)
    require(H(raw)==METRIC,'unexpected canonical metric')
    class Snapshot:
        def read_text(self,encoding):
            require(encoding=='utf8','metric encoding')
            return raw.decode(encoding)
        def __str__(self):return 'score_docnew.py'
    snapshot=Snapshot()
    def safe(path):
        require(path==SOURCE,'unexpected metric source')
        return snapshot
    def digest(item):
        require(item is snapshot,'metric snapshot mismatch')
        return H(raw)
    metric=extract('R10/offline10.py','metric',OFFLINE_LF,dict(ast=ast,safe=safe,digest=digest))
    return metric()

def read_rows():
    return extract('R5/Doc_phase/prepare_phase.py','read_rows',PHASE_LF,{})

def normalize(s):
    require(isinstance(s,str),'expected text')
    return ' '.join(s.casefold().split())

def edits(a,b):
    """Independent bit-vector Levenshtein distance over normalized Unicode characters."""
    if len(a)>len(b):a,b=b,a
    if not a:return len(b)
    equal={}
    for i,letter in enumerate(a):equal[letter]=equal.get(letter,0)|(1<<i)
    n=len(a);top=1<<(n-1)
    positive=-1;negative=0
    for letter in b:
        hit=equal.get(letter,0)
        vertical=hit|negative
        horizontal=(((hit&positive)+positive)^positive)|hit
        insert=negative|~(horizontal|positive)
        remove=positive&horizontal
        n+=int(bool(insert&top))-int(bool(remove&top))
        insert=(insert<<1)|1
        positive=(remove<<1)|~(vertical|insert)
        negative=insert&vertical
    return n

def soft(text,answers):
    require(isinstance(answers,(list,tuple)) and len(answers)>0,'empty references')
    x=normalize(text)
    return max(1-edits(x,y)/max(1,len(x),len(y)) for y in map(normalize,answers))

def check_trace(rec):
    """Check actual token history, including the first terminating token and tie handling.
    Tokenizer re-decoding is independently sampled by the model-specific scorer.
    """
    tag=rec['tag']
    require(tag in STOP,'unknown model tag')
    stops=STOP[tag]
    require(len(rec['sequence'])==len(rec['hist'])==2 and all(map(is_digest,rec['hist'])),'two history digests')
    if 'length' in rec:
        require(len(rec['length'])==2 and all(type(n) is int and n>0 for n in rec['length']),'history lengths')
    for step,k in enumerate(('first','own')):
        a=rec[k];seq=rec['sequence'][step]
        content=a['ids'];raw=seq['ids'];n=seq['length']
        require(isinstance(a['text'],str) and type(a['eos']) is bool,'answer encoding')
        require(isinstance(content,list) and isinstance(raw,list),'token lists')
        require(type(n) is int and 1<=n<=24 and n==len(raw)==len(seq['top']),'generated length')
        require(all(type(x)is int and x>=0 for x in raw+content),'noninteger token')
        ix=next((i for i,x in enumerate(raw) if x in stops),n)
        require(a['eos']==(ix<n) and n==ix+int(a['eos']) and (a['eos'] or n==24),'stop or cap mismatch')
        require(raw[:ix]==content,'generated tokens disagree with answer record')
        require(bool(content) or not a['text'].strip(),'nonempty decoded empty token sequence')
        for tok,top in zip(raw,seq['top']):
            require(len(top)==3,'top2 width')
            x,y,gap=top
            require(type(x)is int and type(y)is int and x>=0 and y>=0 and x!=y,'top2 token IDs')
            require(isinstance(gap,(float,int)) and math.isfinite(gap) and gap>=0.,'top2 margin')
            # torch.argmax uses the first tied ID. topk may return two different tied IDs.
            require(gap==0. or tok==x,'untied argmax mismatch')

def grade_factory(references,official):
    @functools.lru_cache(65536)
    def both(j,t,text):
        labels=references[j][t]
        exact=official(text,labels)
        smooth=soft(text,labels)
        require(0<=smooth<=1 and exact==(smooth if smooth>.5 else 0.),'independent ANLS mismatch')
        return 100.*exact,100.*smooth
    def grade(j,rec):
        require(type(j) is int and 0<=j<48,'parent out of range')
        check_trace(rec)
        out={}
        for t,key in enumerate(('first','own')):
            v=rec[key]
            anls,smooth=both(j,t,v['text'])
            out[('first','second')[t]]=anls
            out['soft'+str(t+1)]=smooth
            out['cut'+str(t+1)]=int(not v['eos'] and len(v['ids'])==24)
            out['empty'+str(t+1)]=int(not v['text'].strip())
        out['U']=min(out['first'],out['second'])
        out['soft']=min(out['soft1'],out['soft2'])
        out['both']=int(out['U']==100.)
        return out
    return grade

def receipt(raw,phase,expected):
    require(is_digest(expected) and H(raw)==expected,'receipt signature')
    x=json.loads(raw)
    require(x['phase']==phase and x['complete'] is True and x['n_dev']==48 and x['allow']==ALLOW,'stage or incomplete receipt')
    require(all(is_digest(x[k]) for k in ('execution_lock','questions','offsets')),'receipt artifacts')
    return x

def permit(signature,phase):
    require(phase in ('P0','P1') and is_digest(signature),'offline receipt and phase required')
    lock=receipt(read(HERE/(phase+'.receipt.json')),phase,signature)
    if phase=='P1':
        raw=read(HERE/'P0.receipt.json')
        prior=receipt(raw,'P0',H(raw))
        require(all(prior[k]==lock[k] for k in ('execution_lock','questions','offsets','allow')),'P0 and P1 disagree')
    require(H(read(HERE/'execution.lock.json'))==lock['execution_lock'],'execution lock')
    paths=(ROOT/'R10/allow10.json',HERE/'audit/questions.json',HERE/'audit/offsets.json')
    checked=[]
    for p,k in zip(paths,('allow','questions','offsets')):
        raw=read(p)
        require(H(raw)==lock[k],'unexpected '+k+' hash')
        checked.append(json.loads(raw))
    return checked

def plan(allow,questions,offsets):
    dev=allow['dev']
    require(len(dev)==len(questions)==len(offsets)==48,'DEV48 only')
    seen=set();targets={};parents=set()
    cal={int(q['qid'].rsplit(':',1)[1]) for q in allow['cal']}
    require(len(cal)==12,'CAL identity')
    for j,(w,q,pair) in enumerate(zip(dev,questions,offsets)):
        require(w['j']==q['j']==j and w['i']==q['i'] and w['src']==q['src'],'old page order')
        require(w['group']==('DEV2' if j<24 else 'DEV1'),'old half')
        require(is_digest(w['parent']) and w['parent'] not in parents,'parent identity')
        parents.add(w['parent'])
        require(type(pair)is list and len(pair)==len(q['questions'])==len(w['qids'])==2,'only two registered questions')
        for t,offset in enumerate(pair):
            require(type(offset)is int and offset>=0 and offset not in targets,'row offset')
            item=q['questions'][t];qid=w['qids'][t]
            require(item['id']==qid and re.fullmatch(r'r8doc:[0-9]+',qid) and type(item['q'])is str,'question identity')
            n=int(qid.split(':')[1])
            require(n not in seen and n not in cal,'duplicate question or calibration overlap')
            seen.add(n)
            targets[offset]=(j,t,qid,item['q'],w['parent'])
    require(len(targets)==len(seen)==96,'exactly 96 physical rows')
    return targets

def answers(pf,targets,selected,metric):
    require(len(targets)==96 and all(0<=i<pf.metadata.num_rows for i in targets),'physical range')
    # Column pruning at row-group read. take(offsets) precedes any conversion to Python values.
    seen=set();answers=[[None,None] for _ in range(48)]
    for pos,item in selected(pf,targets,list(FIELDS)):
        require(pos in targets and pos not in seen,'row receipt')
        seen.add(pos)
        j,t,qid,q,parent=targets[pos]
        require('r8doc:'+str(item['questionId'])==qid and item['question']==q,'wrong approved question')
        require(H(item['ucsf_document_id'].encode('utf8'))==parent,'source mismatch')
        refs=item['answers']
        require(isinstance(refs,list) and refs and all(isinstance(z,str) and z.strip() for z in refs),'missing valid alternatives')
        require(metric(refs[0],refs)==1.,'reference canonicalization')
        answers[j][t]=tuple(refs)
    require(len(seen)==96 and all(all(r) for r in answers),'incomplete approved rows')
    return tuple(tuple(r) for r in answers)

def unlock(sha,phase='P0'):
    """Offline only. Authenticate the frozen phase before resolving the permitted shard."""
    allow,questions,offsets=permit(sha,phase)
    approved=plan(allow,questions,offsets)
    metric=original()
    selected=read_rows()
    import pyarrow.parquet as pq
    shard=strict(ROOT/'R7/Doc_new/train-00003-of-00012.parquet')
    with pq.ParquetFile(shard) as pf:
        refs=answers(pf,approved,selected,metric)
    grade=grade_factory(refs,metric)
    grade.receipt=dict(phase=phase,receipt_sha256=sha,n_documents=48,n_questions=96,
                       fields=list(FIELDS),selector='read_row_group.take',allow=ALLOW,
                       metric=METRIC,offline_lf=OFFLINE_LF,prepare_lf=PHASE_LF)
    return grade
