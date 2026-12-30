"""Only generated strings, fake tokens and a pyarrow in-memory buffer. Never call the real unlock path."""
from pathlib import Path
import hashlib,sys,json,random
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import metric12 as m

def fail(call):
    try:call()
    except (ValueError,KeyError,FileNotFoundError):return
    raise AssertionError('negative case accepted')

def hx(s):return m.H(str(s).encode())
def raw(x):return json.dumps(x,sort_keys=True).encode()

def sample():
    allow={'dev':[],'cal':[dict(qid=f'cal:{1000+j}') for j in range(12)]}
    questions=[];offsets=[]
    table=[]
    for i in range(144):
        j,t=divmod(i,3)
        d=f'document{j}'
        table.append(dict(questionId=i,ucsf_document_id=d,question='Q'+str(i),
                          answers=['invalid'] if t==2 else (['alpha','Alpha L'] if t==0 else ['Straße   4','Z']),
                          ignored='never projected'))
        if t!=0:continue
        ids=[f'r8doc:{i}',f'r8doc:{i+1}']
        offsets.append([i,i+1])
        allow['dev'].append(dict(i=j+3,j=j,group='DEV2' if j<24 else 'DEV1',
                                 parent=hx(d),src=hx(j),qids=ids))
        questions.append(dict(i=j+3,j=j,src=hx(j),questions=[dict(id=q,q='Q'+str(i+l))for l,q in enumerate(ids)]))
    return allow,questions,offsets,table

def turn(tag,text,cap=False):
    ids=[29]*24 if cap else ([29] if text else [])
    allids=ids if cap else ids+[m.STOP[tag][-1]]
    return dict(text=text,ids=ids,eos=not cap),dict(ids=allids,length=len(allids),top=[[x,x+3,.5] for x in allids])

def record(tag,text='  ALPHA ',text2='STRASSE 4',cap=False):
    a,t=turn(tag,text)
    b,u=turn(tag,text2,cap)
    return dict(tag=tag,hist=[hx('a'),hx('b')],length=[3,7],sequence=[t,u],first=a,own=b)

def run():
    metric=m.original();selected=m.read_rows()
    assert metric('a',['ab'])==0. and m.soft('a',['ab'])==.5
    assert metric('aB',['ABC'])==m.soft('aB',['ABC'])
    assert metric('', ['something'])==m.soft('', ['something'])==0.
    rng=random.Random(12013)
    for _ in range(1200):
        def rnd():return ''.join(rng.choices('Ωβäá aBß👀🍉文豆\n\t',k=rng.randrange(0,115)))
        a,b=rnd(),rnd()
        assert m.edits(a,b)==metric.__globals__['distance'](a,b)
        if b.strip():
            s=m.soft(a,[b,'X'])
            assert metric(a,[b,'X'])==(s if s>.5 else 0.)
    a,q,o,t=sample()
    approved=m.plan(a,q,o)
    fail(lambda:m.plan(a,q,[[0,0]]+o[1:]))
    fail(lambda:m.plan(a,q,[[0,1,2]]+o[1:]))
    fail(lambda:m.plan(a,q[::-1],o))
    wrong=dict(a,cal=[{'qid':'cal:0'}]+a['cal'][1:])
    fail(lambda:m.plan(wrong,q,o))
    buf=pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(t),buf,row_group_size=13)
    with pq.ParquetFile(pa.BufferReader(buf.getvalue())) as pf:
        chosen=m.answers(pf,approved,selected,metric)
        assert len(chosen)==48 and all(len(k)==2 for k in chosen)
        assert all('invalid' not in item for pair in chosen for item in pair)
        fail(lambda:m.answers(pf,dict(approved,**{'5':1}),selected,metric))
    grader=m.grade_factory(chosen,metric)
    for tag in 'BENMQ':
        x=grader(47,record(tag))
        assert x['U']==x['first']==x['second']==x['soft1']==x['soft2']==x['soft']==100.
        assert x['both']==1 and x['cut1']==x['cut2']==x['empty1']==x['empty2']==0
    assert grader(1,record('N',text=''))['empty1']==1
    assert grader(1,record('E',text2='Z',cap=True))['cut2']==1
    assert grader(1,record('Q',text2='ZA'))['soft']==50. and grader(1,record('Q',text2='ZA'))['U']==0.
    fail(lambda:grader(-1,record('M')))
    for bad in ('duplicate_stop','truncated','foreign_stop','top','hist','argmax'):
        x=record('B')
        if bad=='duplicate_stop':x['first']['ids'][0]=1;x['sequence'][0]['ids'][0]=1
        if bad=='truncated':x['first']['eos']=False
        if bad=='foreign_stop':x['sequence'][1]['ids'][-1]=151645
        if bad=='top':x['sequence'][0]['top'][0][2]=-0.1
        if bad=='hist':x['hist'].pop()
        if bad=='argmax':x['sequence'][0]['top'][0][0]=15
        fail(lambda:grader(0,x))
    tie=record('B')
    tie['sequence'][0]['top'][0]=[20,21,0.]
    assert grader(0,tie)['both']==1
    # Receipts are pure fixtures. Any attempt to open a real file via m.read fails.
    h=m.H(raw(a));execution=b'test-lock'
    obj=dict(phase='P0',complete=True,n_dev=48,allow=h,execution_lock=m.H(execution),questions=m.H(raw(q)),offsets=m.H(raw(o)))
    files={'P0.receipt.json':raw(obj),'P1.receipt.json':raw(dict(obj,phase='P1')),
           'allow10.json':raw(a),'execution.lock.json':execution,'questions.json':raw(q),'offsets.json':raw(o)}
    record_access=[]
    def mem(path):
        record_access.append(path.name)
        if path.name not in files:raise FileNotFoundError()
        return files[path.name]
    with patch.object(m,'ALLOW',h),patch.object(m,'read',mem):
        fail(lambda:m.permit('bad','P0'))
        assert not record_access
        fail(lambda:m.permit(hx('incorrect'),'P0'))
        assert record_access==['P0.receipt.json']
        for phase in ('P0','P1'):
            assert m.permit(m.H(files[phase+'.receipt.json']),phase)==[a,q,o]
        files['P0.receipt.json']=raw(dict(obj,complete=False))
        fail(lambda:m.permit(m.H(files['P1.receipt.json']),'P1'))
        fail(lambda:m.permit(m.H(files['P0.receipt.json']),'P0'))
        files['P0.receipt.json']=raw(obj)
        files['execution.lock.json']=b'changed'
        fail(lambda:m.permit(m.H(files['P0.receipt.json']),'P0'))
        files['execution.lock.json']=execution
        files['offsets.json']=raw(o[::-1])
        fail(lambda:m.permit(m.H(files['P0.receipt.json']),'P0'))
    return dict(synthetic=True,random_unicode_pairs=1200,ids=96,parents=48,third_questions_selected=0,
                token_checks=True,receipt_checks=True,parquet='memory-only',metric_sha=m.METRIC,passed=True)
if __name__=='__main__':print(json.dumps(run()))
