"""Independent CPU membership and local-scoring verification. No predictions or legacy answers."""
import ast,io,json,zipfile
from collections import defaultdict
from pathlib import Path
from PIL import Image
from unittest.mock import patch
import prepare_phase as p
import score_phase as s

def reject(f):
    try:f()
    except (ValueError,KeyError):return
    raise AssertionError("malformed control accepted")
def run():
    if not __debug__:raise RuntimeError("run with assertions enabled")
    prior=json.loads(p.OLDLOCK.read_bytes())
    assert p.digest(p.OLDLOCK)==p.PRIOR_SHA
    p.export()
    s.export_labels()
    frozen=json.loads(p.LOCK.read_bytes())
    x,y=prior['selected'],frozen['selected']
    assert frozen['old_prefix_matches']==96 and frozen['skipped_eligible_ranks']==[]
    assert [a['eligible_rank'] for a in y]==list(range(97,193))
    assert prior['seed']==frozen['seed']==p.SEED and prior['guards']==frozen['guards']
    assert prior['r18_projections']==frozen['r18_projections']
    for field in ['parent','row','docId','sha','rgb','dhash64']:
        assert len({a[field]for a in x+y})==192
    assert len({a['qid'].split(':')[1]for a in x+y})==192
    assert min((a['dhash64']^b['dhash64']).bit_count() for a in x for b in y)>2
    guards,_,_,_,_,ab,r4=p.make_guards()
    banned=set().union(*guards.values(),ab,r4)
    assert not banned&{a['parent']for a in y}
    pf=p.source()
    metadata=pf.read(columns=['ucsf_document_id','ucsf_document_page_no','questionId','docId','data_split']).to_pylist()
    by=defaultdict(list)
    for i,r in enumerate(metadata):
        by[p.H(r['ucsf_document_id'])].append((i,r))
    order=sorted((p.H(p.SEED+'/parent/'+k),k) for k in by if k not in banned)
    assert len(order)==402
    for rank,r in enumerate(x+y):
        _,parent=order[rank]
        # Lexicographic pair of page hash and question hash is equivalent to the original two stages.
        i,row=min(by[parent],key=lambda z:(p.H(p.SEED+'/page/'+parent+'/'+str(z[1]['ucsf_document_page_no'])),p.H(p.SEED+'/question/'+str(z[1]['questionId']))))
        assert (parent,i,str(row['questionId']),row['docId'])==(r['parent'],r['row'],r['qid'].split(':')[1],r['docId'])
    with zipfile.ZipFile(s.ZIP) as z:
        assert z.testzip() is None and len(z.infolist())==97 and not z.comment
        assert set(z.namelist())=={'index.json'}|{str(i)+'.jpg'for i in range(96)}
        assert all(t.compress_type==0 and not t.extra and not t.comment for t in z.infolist())
        for i,(row,m) in enumerate(zip(s.index(),y)):
            assert set(row)=={'id','sha','qs'} and row['id']==str(i) and len(row['qs'])==1 and set(row['qs'][0])=={'id','q'}
            assert row['qs'][0]['id'].startswith('docphase:')
            raw=z.read(f'{i}.jpg')
            assert p.H(raw)==m['sha']==row['sha']
            with Image.open(io.BytesIO(raw)) as im:
                assert list(im.size)==m['wh'] and p.H(im.convert('RGB').tobytes())==m['rgb']
    old=p.ROOT/'旧课题再选题/机会验证/score_vision.py'
    body=[a for a in ast.parse(old.read_bytes()).body if isinstance(a,ast.FunctionDef) and a.name in ('canonical','dist','score')]
    ns={}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(old),'exec'),ns)
    for q,ans in s.labels().items():
        for raw in [ans[0],ans[-1],ans[0].swapcase(),'','a b','  alpha\nBeta ','1.5','XX']:
            assert ns['score'](raw,ans)==(s.score_id(q,raw),s.exact_id(q,raw))
    assert s.score('ab',['ac'])==0
    fake={q:"control"for q in s.ids()}
    assert s.evaluate(fake)==s.evaluate(dict(reversed(list(fake.items()))))
    reject(lambda:s.evaluate(dict(list(fake.items())[1:])))
    reject(lambda:s.evaluate({**fake,'extra':'no'}))
    reject(lambda:s.score('a',[]))
    reject(lambda:s.score(None,['a']))
    with patch.object(Path,'open',return_value=io.StringIO('{"id":"x","pred":"a"}\n'*2)):
        reject(lambda:s.load_preds('duplicate'))
    assert p.digest(p.OLDLOCK)==p.PRIOR_SHA
    print('PASS: 192/192 ranked identities, 96 fresh sources disjoint, 768 ANLS/EM controls, 5 malformed inputs rejected')
if __name__=='__main__':run()
