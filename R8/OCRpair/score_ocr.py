"""Offline TextVQA ten-vote MMF consensus scoring. Do not use oracle boxes for blind inference."""
from pathlib import Path
import argparse,hashlib,importlib.util,zipfile,json,math
from functools import lru_cache
from statistics import mean
from collections import Counter
HERE=Path(__file__).resolve().parent
def check(ok,msg):
    if not ok:raise ValueError(msg)
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
check(h(HERE/'prepare_ocr.py')=='beac9bb4b4a7036f603888272dd35edd39e592060cd6659d598b51dd9444538a','selector changed')
spec=importlib.util.spec_from_file_location('_r8_ocr_select',HERE/'prepare_ocr.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
check(h(HERE/'alignment.local')=='35037bc281331f4b3957b194fe45403aef9c63dd68eebb3b660e5ed306048ed9','alignment changed')
M=p.read(HERE/'alignment.local')
def group(r,name):
    if name=='all':return True
    if name in ('near','far','same'):return r['group']==name
    if name=='different':return r['group']!='same'
    if name in ('clean','strict'):
        ok=r['group']!='same' and r['iou']==0 and max(r['cross_score'])==0
        return ok and (name=='clean' or not any(r['one_char']+r['other_cue']+r['own_cue']))
    if name in ('near20','far40'):return r['extreme']==('near' if name=='near20' else 'far')
    raise KeyError(name)
def indices(name='different'):return [r['index'] for r in M['rows']if group(r,name)]
@lru_cache(None)
def index():
    zf=HERE/'ocr96.zip';side=HERE/'ocr96.json';box=HERE/'ocr_boxes.json'
    check(h(zf)==M['zip'] and h(side)==M['side'] and h(box)==M['boxes'],'changed inputs')
    xy=p.read(box)
    with zipfile.ZipFile(zf)as z:
        check(z.testzip()is None and z.namelist()==[f'{i}.jpg'for i in range(96)]+['index.json'],'invalid archive')
        check(not z.comment and all(f.compress_type==zipfile.ZIP_STORED and not f.extra and not f.comment for f in z.infolist()),'noncanonical zip')
        items=json.loads(z.read('index.json'))
        check(p.read(side)==[dict(index=i,**v)for i,v in enumerate(items)] and len(xy)==len(items)==96,'ordering')
        for i,(r,x,b)in enumerate(zip(items,M['rows'],xy,strict=True)):
            check(set(r)=={'id','sha','qs'}and r['id']==str(i)and x['index']==i,'schema')
            check(len(r['qs'])==2 and all(set(u)=={'id','q'} for u in r['qs'])and [u['id']for u in r['qs']]==x['qids'],'questions')
            check(set(b)=={'index','sha','boxes'} and b['index']==i and len(b['boxes'])==2,'privileged fields')
            check(p.H(z.read(f'{i}.jpg'))==r['sha']==x['sha']==b['sha'],'image binding')
            for a in b['boxes']:
                check(len(a)==4 and all(isinstance(v,float)and math.isfinite(v)for v in a),'coordinates')
                check(0<=a[0]<a[2]<=1 and 0<=a[1]<a[3]<=1,'rectangle')
    return items
def ids(name='all'):return [q['id']for i in indices(name)for q in index()[i]['qs']]
@lru_cache(None)
def _refs():
    check(h(p.ORIG)==M['annotations'],'source changed')
    raw={str(r['question_id']):r for r in p.read(p.ORIG)['data']}
    refs={}
    for page,row in zip(index(),M['rows']):
        for v in page['qs']:
            key=v['id'];r=raw[key.split(':')[-1]]
            check(r['image_id']==row['source']and r['question']==v['q']and len(r['answers'])==10,'invalid votes')
            check(key not in refs,'duplicate question')
            refs[key]=r['answers']
    check(len(refs)==192 and p.H(p.enc(refs))==M['references'],'reference mapping')
    return refs
def score_id(key,text):
    """Original prediction text -> ten-annotator soft score, range 0 to 1."""
    return p.score(text,_refs()[key])
def evaluate(predictions,name='different'):
    allowed=set(ids(name));allkeys=set(ids())
    check(set(predictions) in (allowed,allkeys),'expected all questions or exactly the selected subgroup')
    z={}
    for i in indices(name):
        q=index()[i]['qs'];z[i]=[score_id(v['id'],predictions[v['id']])for v in q]
    return dict(group=name,pages=len(z),questions=2*len(z),q1=mean(v[0]for v in z.values()),
                q2=mean(v[1]for v in z.values()),mean=mean(mean(v)for v in z.values()),
                min_mean=mean(min(v)for v in z.values()),both_full=mean(min(v)==1 for v in z.values()),per_page=z)
def verify():
    check(h(p.OCR)==M['ocr']and h(HERE/'protocol.md')==M['policy'],'source changed')
    images=p.read(p.OCR);boxes=p.read(HERE/'ocr_boxes.json');refs=_refs()
    check([len(indices(k)) for k in ['different','near','far','same','clean','strict','near20','far40']]==[81,41,40,15,58,45,28,31],'group drift')
    check(len({v['sha']for v in M['rows']})==len({v['source']for v in M['rows']})==96,'duplicates')
    perfect={}
    with zipfile.ZipFile(HERE/'ocr96.zip') as z:
        for i,r in enumerate(M['rows']):
            k=r['source'];x=images['imgs'][k];W,H=r['wh']
            pix,dh,wh=p.hashes(z.read(f'{i}.jpg'))
            check((pix,dh,wh)==(r['rgb'],r['dhash64'],(W,H)) and (W,H)==(x['width'],x['height']),'recomputed identity')
            for j,(key,aid) in enumerate(zip(r['qids'],r['aids'])):
                ann=images['anns'][aid];token=ann['utf8_string']
                val=p.norm(token);consensus=p.ev.answer_processor(token)
                check(val and consensus and ann['image_id']==k,'box ownership')
                votes=Counter(p.norm(t)for t in refs[key])
                check(votes[val]==max(votes.values())==r['votes'][j] and votes[val]>=5,'vote mismatch')
                alts=[images['anns'][b]['utf8_string']for b in images['imgToAnns'][k]]
                check(sum(p.norm(word)==val for word in alts)==1 and sum(p.ev.answer_processor(word)==consensus for word in alts)==1,'nonunique box')
                xywh=ann['bbox'];x0,y0=xywh[0]/W,xywh[1]/H
                xy=[max(0.,x0),max(0.,y0),min(1.,x0+xywh[2]/W),min(1.,y0+xywh[3]/H)]
                check(max(abs(a-b)for a,b in zip(boxes[i]['boxes'][j],xy))<1e-10,'box ordering')
                check(score_id(key,token)==1,'transcribed token does not receive full credit')
                perfect[key]=token
    check(evaluate(perfect,'all')['mean']==1,'metric mismatch')
    print('96 original images, 192 unique questions, ten votes each. Verified unique word boxes and soft scores.')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    one=cli.add_mutually_exclusive_group(required=True)
    one.add_argument('--verify',action='store_true');one.add_argument('--replay',action='store_true')
    one.add_argument('--pred',type=Path)
    cli.add_argument('--group',default='different')
    a=cli.parse_args()
    if a.replay:p.build()
    if a.verify or a.replay:verify()
    else:
        outputs={}
        for line in a.pred.read_text(encoding='utf8').splitlines():
            x=json.loads(line)
            check(x['id']not in outputs and isinstance(x['pred'],str),'invalid prediction')
            outputs[x['id']]=x['pred']
        print(json.dumps({k:v for k,v in evaluate(outputs,a.group).items()if k!='per_page'}))

