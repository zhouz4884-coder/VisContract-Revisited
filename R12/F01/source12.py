"""Only exact matches in R8's already materialized historical two-question main panel.
No discovery and no label reader. NEVER parse the full question file. Actual answer rows
are only sought by the post-receipt scorer using two pre-identified physical row offsets."""
import hashlib,json,mmap,re,sys
from pathlib import Path
D=Path(__file__).resolve().parent;ROOT=D.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def strict(p):
    if p.resolve(strict=True)!=p or not p.is_relative_to(ROOT):raise ValueError('not a verified direct file')
    return p
def allowed():
    q=strict(ROOT/'R10/allow10.json').read_bytes()
    assert sha(q)=='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a'
    a=json.loads(q)
    assert len(a['cal'])==12 and len(a['dev'])==48
    for field in ['parent','src']:assert len({t[field]for t in a['cal']+a['dev']})==60
    assert len({v for t in a['dev']for v in t['qids']}|{i['qid']for i in a['cal']})==108
    return a
def pick(j):
    if type(j)!=int or j not in range(48):raise PermissionError('outside DEV')
    w=allowed()['dev'][j];assert w['j']==j
    return w
def extract(j):
    w=pick(j);i=w['i'];q1,q2=w['qids']
    tag=('{"id":"%s","index":%d,"qs":[{"id":"%s","q":'%(i,i,q1)).encode()
    tail=('],"sha":"%s"}'%w['src']).encode()
    end=('},{"id":"%s","q":'%q2).encode()
    where=ROOT/'R8/Doc_dialog'
    with strict(where/'dialog96.json').open('rb')as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as a:
        start=a.find(tag);assert start>=0
        stop=a.find(tail,start,min(len(a),start+65536));assert stop>start
        assert a.find(end,start,stop)>start
        obj=json.loads(a[start:stop+len(tail)])
        assert obj['sha']==w['src'] and obj['index']==i and [q['id']for q in obj['qs']]==w['qids']
    # Explicitly extract only the two matching physical offsets associated with this known pair.
    anchor=('"qid":["%s","%s"'%(q1,q2)).encode()
    with strict(where/'selection.lock').open('rb')as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as a:
        k=a.find(anchor);assert k>=0
        z=a.find(b'"rows":[',k,k+512);assert z>0
        match=re.compile(rb'"rows":\[(\d+),(\d+)').match(a,z)
        ix=list(map(int,match.groups()));assert len(ix)==2
        assert a.find(('"parent":"'+w['parent']+'"').encode(),max(0,k-512),k)>0
        assert a.find(('"sha":"'+w['src']+'"').encode(),z,z+256)>0
    return dict(j=j,i=i,src=w['src'],questions=obj['qs']),ix
def emit():
    docs=[];ids=[];audit=[]
    for j in range(48):
        item,rr=extract(j);ids.append(rr);docs.append(item)
        audit.append(dict(j=j,src=item['src'],qids=[q['id']for q in item['questions']],digest=sha(json.dumps(item,sort_keys=True).encode())))
    assert len(set(sum(ids,[])))==96
    for name,data in [('audit/questions.json',docs),('audit/offsets.json',ids),('audit/history_access.json',audit)]:
        with (D/name).open('x',encoding='utf8')as f:json.dump(data,f,ensure_ascii=False)
    print('exact-key materialization',len(docs),len(set(sum(ids,[]))))
if __name__=='__main__':emit()
