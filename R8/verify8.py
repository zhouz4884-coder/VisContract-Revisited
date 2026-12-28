"""Read-only validation by default. --seal additionally creates a ledger after all runs and reviews finish."""
from pathlib import Path
import csv,json,hashlib,ast,sys,re
P=Path(__file__).resolve().parent;R=P/'results'
def digest(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest')else hashlib.sha256(f.read()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def serialized(x):return hashlib.sha256((json.dumps(x,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
def inp(s):
    if s.startswith(('ocr','gqa','viz'))and s.endswith(('.json','.zip')):return P/{'ocr':'OCRpair','gqa':'Grounded','viz':'Viz'}[s[:3]]/s
    if s.startswith('doc_test'):return P.parent/'R6'/'Doc_test'/s
    if 'doc_ring96'in s:return P.parent/'R5'/'Doc_ring'/Path(s).name
    if s.startswith('natural64')or s=='natural_prompt.py':return P/'Natural'/s
    if s.startswith(('dialog96','reserve96','cal12')):return P/'Doc_dialog'/s
    if s in ('protocol.md','predictions.json'):return P.parent/'R6'/s
    return P/s
def archives(k):
    desc=read(P/('Digest'+k+'.json'));assert desc['script']==digest(P/'readback.py')
    w=read(R/('Bank'+k+'.json'));r=read(R/('Talk'+k+'.json'))
    assert r['env']['origin']==w['attestation']['env'] and len(desc['rows'])==len(r['items'])==len(w['items'])==96
    total=0;unique=set()
    for left,right,copy in zip(w['items'],r['items'],desc['rows']):
        assert left['qids']==right['qids']and copy==right['storage']and len(copy)==15
        for key,m in copy.items():
            assert left['storage'][key]['sha']==m['sha']and left['storage'][key]['bytes']==m['bytes']
            total+=m['bytes'];unique.add(m['sha'])
    return dict(files=1440,unique_digests=len(unique),bytes=total)
def run(receipt,seal):
    d=read(receipt);out=dict(server_utc=d['utc'],receipt=digest(receipt),jobs={},pending=[],banks={},deps={})
    assert d['data']['../R7/receipt.json']=='6bb0c746dd986ed8c100fac959b268e64cf7f832ccb906a53cb0094eee4da958'
    for key in ['source','data']:
        for k,h in d[key].items():
            path=inp(k);assert digest(path)==h,path
    for k,digest0 in d['price'].items():
        raw=read(P.parent/'R6'/'results'/('Price'+('Fix'if k=='B'else '')+k+'.json'))
        assert raw['attestation']['env']==serialized(raw['env'])==digest0
    for k,v in d['jobs'].items():
        p=R/(k+'.json')
        if not p.is_file():out['pending'].append(k);continue
        x=read(p);e=x['env'];a=x['attestation']
        assert v['env']==serialized(e)==a['env']and v['items']==a['items']==list(map(serialized,x['items'])),k
        assert d['logs'][k]['sha']==a['log'] and d['logs'][k]['finished'],k
        for label in ('engine','script','visual','driver','train','executor','quant','chat','bench','archive','core','projection'):
            if label=="train"and k.startswith("Extra"):
                assert e["train"]==d["jobs"]["Dev"+k[-1]]["env"]and e["low"]==d["jobs"]["Low"+k[-1]]["env"]
                continue
            if label in e and isinstance(e[label],str)and len(e[label])==64:assert e[label]in d['source'].values(),(k,label)
        out['jobs'][k]=dict(n=len(x['items']),sha=digest(p))
    for k,u in d['archives'].items():
        assert digest(P/('Digest'+k+'.json'))==u
        out['banks'][k]=archives(k)
    print('verified',len(out['jobs']),sum(t['n']for t in out['jobs'].values()),'items',out['banks'],'pending',out['pending'])
    if not seal:return
    assert out['receipt']=='e285a4fb8e8a5c97c68a4fc0930e0001523726e55e1622a3a8446af0da319913'
    for name,rec in d['logs'].items():
        if rec['queue']:assert rec['finished']and all(z.endswith(' 0')for z in rec['queue']),(name,rec)

    assert not out['pending']and len(out['banks'])==4
    baseline=read(P/'interim.json')
    assert digest(P/'interim.json')=='d1928b5d5fc9657e55b8d974de9348400e3a6dc0253f05598d527745bb83b702'
    for label in ('source','data','checks','archives','price'):
        for k,t in baseline[label].items():assert d[label][k]==t,(label,k)
    for k,t in baseline['jobs'].items():
        assert d['jobs'][k]['env']==t['env'] and d['jobs'][k]['items'][:len(t['items'])]==t['items'],k
    out['interim_prefixes']=len(baseline['jobs'])
    count={k+t:n for t in 'NMBE'for k,n in [('Bank',96),('Talk',96),('Dev',96),('Nat',64),('Extra',64),('Path',96),('Low',96),('Pair',96),('Three',66),('Carry',96)]}
    for x,sub,base,n in [('Scene','OCRpair','ocr',96),('Object','Grounded','gqa',96),('Viz','Viz','viz',64)]:
        if base+str(n)+'.zip' in d['data']:
            assert digest(P/sub/(base+str(n)+'.json'))==d['data'][base+str(n)+'.json']
            for k in 'BN':
                count[x+k]=n
                env=read(R/(x+k+'.json'))['env']
                for f,sha in env['inputs'].items():assert digest(inp(f))==sha
    count.update(PJBuildB=24,PJReadB=24,KVBench=24,TinyWrite=24,TinyRead=24,DriftB=96,DriftN=96)
    assert len(count)==53 and len(out['jobs'])==53
    assert {k:q['n']for k,q in out['jobs'].items()}==count
    for name in ('Scene','Object'):
        for tag in 'BN':
            raw=read(R/(name+tag+'.json'))
            assert all(t['duplicate']and len(t['qids'])==2 for t in raw['items'])
        panel=R/(name+'_panel.csv')
        assert panel.exists() and (R/(name+'_localized.csv')).exists()
    assert (R/'viz_results.csv').exists()
    for f in ['Scene0','Scene1','Object0','Object1','Viz0','Viz1']:
        assert d['logs'][f]['finished']and d['logs'][f]['queue']

    for k in ('Natural','Query','Plan','Talk','Compact','Transfer','Path','Match','Long','Carry','Time'):
        for i in ('0','1')if k!='Time'else ('0',):
            v=d['logs'][k+i];assert v['finished']and v['queue']and all(record.endswith(' 0')for record in v['queue']),(k,i)
    assert d['logs']['Economic0']['finished']and all(m.endswith(' 0')for m in d['logs']['Economic0']['queue'])
    tiny=read(R/'TinyWrite.json');z=read(R/'TinyRead.json')
    for a,b in zip(tiny['items'],z['items']):
        for k,w in a['records'].items():
            assert w['sha']==b['records'][k]['sha'] and w['bytes']==b['records'][k]['bytes']
    assert len(d['extra_checks'])==72
    for i,j in enumerate(tiny['items']):
        for k,v in j['records'].items():
            assert d['extra_checks'][f'TinyWrite/p{i:04d}/{k}.bin']==dict(sha=v['sha'],bytes=v['bytes'])
    assert d['logs']['ByteCheck']['finished']and d['logs']['Preflight']['finished']
    assert len(d['checks'])==24
    pj=read(R/'PJBuildB.json')
    for j,t in enumerate(pj['items']):
        assert d['checks'][f'PJBuildB/p{j:04d}.bin']==dict(sha=t['sha'],bytes=t['bytes'])
    for f in ('R7/CHECKSUMS.sha256','R6/CHECKSUMS.sha256','R6/score.py','R6/Doc_test/score_r6doc.py','机制测量论文写作与审稿资料包_20261228/SOURCE_MANIFEST.json'):
        out['deps'][f]=digest(P.parent/f)
    assert out['deps']['R7/CHECKSUMS.sha256']=='4a2aa1554717029677d4f62f86502756c0a705a56c26c86b61d3d2ae21aade42'
    assert out['deps']['R6/CHECKSUMS.sha256']=='47f6f906e5ec6f821c14f894ad24c8217540ef42c991ccee736c24a2471cba8b'
    for k,n in [('natural',4),('extra',8),('dev',4),('talk_panel',15),('talk_models',60),('talk_checks',320),('low_models',52),
      ('timings',480),('tiny_times',384),('carry_models',56),('matched_all',1536),('third_models',28),('path',72),('path_pairs',32)]:
        with (R/(k+'.csv')).open(encoding='utf8')as fp:assert len(list(csv.DictReader(fp)))==n,k
    files=[p for p in P.rglob('*')if p.is_file()and not any(v.startswith(('__pycache__','tf522_cpu_','.git'))for v in p.parts)and p.name not in ('CHECKSUMS.sha256','verified.json')and p.suffix not in ('.pyc','.part','.tmp')]
    for f in files:
        if f.suffix=='.py':ast.parse(f.read_text(encoding='utf-8-sig'))
    summary=P/'verified.json';summary.write_text(json.dumps(out,indent=1,ensure_ascii=False)+'\n',encoding='utf8');files.append(summary)
    ledger=P/'CHECKSUMS.sha256'
    ledger.write_text(''.join(digest(p)+'  '+p.relative_to(P).as_posix()+'\n' for p in sorted(files)),encoding='utf8',newline='\n')
    for p in P.glob('*.md'):
        for k in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if not k.startswith(('http://','https://','#')):assert (P/k.split('#')[0]).exists(),(p,k)
    assert all(digest(P/f)==h for h,f in (v.split('  ',1)for v in ledger.read_text(encoding='utf8').splitlines()))
    print(len(files),digest(ledger))
if __name__=='__main__':run(P/'receipt.json','--seal'in sys.argv[1:])