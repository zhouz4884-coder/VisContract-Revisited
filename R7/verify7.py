"""Validate original bytes, offline reconstruction tables, W10 interventions and linked reports."""
import csv,sys,ast,re,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P/'results'
def digest(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as stream:
        while buf:=stream.read(4<<20):h.update(buf)
    return h.hexdigest()
def obj(x):return hashlib.sha256((json.dumps(x,indent=1,ensure_ascii=False)+'\n').encode()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def files(k):
    t=read(P/('storage'+k+'.json'));w=read(R/('Build'+k+'.json'));r=read(R/('Check'+k+'.json'))
    assert t['driver']==digest(P/'bank_check.py') and t['count']==1248
    s={}
    for i,(p,a)in enumerate(zip(w['items'],r['items'])):
        assert p['question']==a['question']==t['questions'][str(i)]
        assert len(p['storage'])==len(a['storage'])==13
        for n,v in p['storage'].items():
            f=f'Build{k}/p{i:04d}/{n}.bin'
            assert t['files'][f]==[v['sha'],v['bytes']] and a['storage'][n]==dict(sha=v['sha'],bytes=v['bytes'])
            s[n]=s.get(n,0)+v['bytes']
    assert s==t['totals']and len(t['files'])==1248
    return dict(files=t['count'],bytes=sum(s.values()))
def run(path,final):
    ref=read(path);out=dict(utc=ref['utc'],receipt=digest(path),registered={},stores={},used={},w10={},uncollected=[])
    assert out['receipt']=='6bb0c746dd986ed8c100fac959b268e64cf7f832ccb906a53cb0094eee4da958'
    assert ref['data']['../R6/receipt_extended.json']=='5f40ef037697b7d052c8dd916cfefe292776a0636cd63ca865e9494e61d654d6'
    for k,h in ref['sources'].items():
        x=P/k if (P/k).is_file()else P.parent/'R6'/k
        assert digest(x)==h,k
    for k,h in ref['data'].items():
        if k.endswith('/env.json'):
            u=read(P.parent/'R6'/'results'/(k.split('/')[-2]+'.json'))
            assert u['attestation']['env']==obj(u['env'])==h
        else:
            base='Doc_new' if k.startswith('doc_new')else '../R6/Doc_test'if k.startswith('doc_test')else '../R6/Chart_test'if k.startswith('chart_test')else '../R6'if k=='predictions.json'else ''
            p=P/base/k
            if 'doc_ring' in k:p=P.parent/'R5'/'Doc_ring'/Path(k).name
            assert digest(p)==h,k
    for k,h in ref['w10'].items():
        p=P/'weights'/k if k.startswith('w10/')else P/k
        assert digest(p)==h,p
        out['w10'][k]=h
    for name,raw in ref['runs'].items():
        p=R/(name+'.json')
        if not p.exists():out['uncollected'].append(name);continue
        x=read(p);env=x['env'];a=x['attestation']
        assert raw['env']==a['env']==obj(env)and raw['items']==a['items']==list(map(obj,x['items'])),name
        assert a['log']==ref['log'][name]['sha']and ref['log'][name]['finished'],name
        for key in ('physical','script','engine','algorithm','protocol','protocol_extra','bridge','gates','bp','alloc','helper','solver','test','supply','margin'):
            if key in env:assert env[key]in ref['sources'].values(),(name,key)
        out['registered'][name]=dict(sha=digest(p),n=len(x['items']))
    for k,h in ref['stores'].items():
        assert digest(P/('storage'+k+'.json'))==h
        out['stores'][k]=files(k)
    print('checked',len(out['registered']),sum(w['n']for w in out['registered'].values()),'records',out['stores'],'missing',out['uncollected'])
    for q in ['Access0','Access1','Rank0','Rank1','Files0','Files1','Cross0','Cross1','Split0','Split1','Supply0','Supply1']:
        assert ref['queues'][q]and all(v.endswith(' 0')for v in ref['queues'][q]),q
    for k in 'NMBE':
        for stage,n in [('Access',192),('Pos',192),('Build',96),('Check',96),('Gate',96),('Split',96),('Quota',96)]:
            assert out['registered'][stage+k]['n']==n
    assert len(out['registered'])==28 and not out['uncollected']
    for f,n in [('access',8),('positions',8),('files',4),('by_page',96),('bridge',4),('heads',24),('interaction',8),('partition',4),('density',4),('by_selector',5),('support_ablation',20),('gate_stability',24)]:
        with (R/(f+'.csv')).open(encoding='utf8')as fp:assert len(list(csv.DictReader(fp)))==n
    for f in [*P.glob('*.py'),*P.glob('LCKV/*.py')]:ast.parse(f.read_text(encoding='utf8'))
    for x in ['Doc_test/score_r6doc.py','Chart_test/score_r6chart.py','score.py','CHECKSUMS.sha256']:
        out['used'][x]=digest(P.parent/'R6'/x)
    assert out['used']['CHECKSUMS.sha256']=='47f6f906e5ec6f821c14f894ad24c8217540ef42c991ccee736c24a2471cba8b'
    if not final:return
    (P/'verified.json').write_text(json.dumps(out,indent=1)+'\n',encoding='utf8')
    ledger=P/'CHECKSUMS.sha256'
    paths=[p for p in sorted(P.rglob('*'))if p.is_file()and p!=ledger and '__pycache__'not in p.parts and p.suffix not in ('.pyc','.part','.tmp')]
    ledger.write_text(''.join(digest(p)+'  '+p.relative_to(P).as_posix()+'\n'for p in paths),encoding='utf8',newline='\n')
    assert all(digest(P/p)==h for h,p in [v.split('  ',1)for v in ledger.read_text(encoding='utf8').splitlines()])
    for f in P.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
            if not link.startswith(('http://','https://','#')):assert (P/link.split('#')[0]).exists(),(f,link)
    print('ledger',len(paths),digest(ledger))
if __name__=='__main__':run(P/'receipt.json','--final'in sys.argv[1:])