"""Check data identities, frozen plan, raw results, independent SHA receipts and script selection."""
from pathlib import Path
import json,hashlib,sys,ast,re
from prior import digest
P=Path(__file__).resolve().parent
R=P/'results'
def object_sha(x):return hashlib.sha256((json.dumps(x,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
def run(snapshot,final):
    v=json.loads((P/snapshot).read_bytes());catalog=json.loads((P/'catalog6.json').read_bytes())
    assert digest(P/'predictions.json')=='1b263da9154faa144facdc23e466159a1ae39908f20368727a73ab7248bf23d7'
    for key,b in v['source'].items():
        assert (P/key).is_file()and b==digest(P/key),key
    for key,b in v['data'].items():
        group=('Doc_test' if key.startswith('doc_test')else 'Chart_test' if key.startswith('chart_test')else 'Modality' if key.startswith('pair64')else '')
        if key.startswith('../R5/'):
            p=P.parent/'R5'/('Doc_ring'if 'doc_ring' in key else 'ChartQA_holdout')/Path(key).name
        else:p=P/group/key
        if key=="强对照.md":p=P/"frozen"/key
        assert digest(p)==b,p
    for k,info in v['models'].items():
        assert info['source']==catalog[k]['repo'] and info['sizes']=={f:b['Size']for f,b in catalog[k]['files'].items()}
    if final:assert len(v['models'])==7
    out=dict(remote_digest=digest(P/snapshot),timestamp=v['stamp'],scripts=len(v['source']),models=len(v['models']),data=len(v['data']),verified={},pending=[])
    for name,m in v['runs'].items():
        dest=R/(name+'.json')
        if not dest.exists():out['pending'].append(name);continue
        x=json.loads(dest.read_bytes())
        assert x['attestation']['env']==m['env']==object_sha(x['env']),name
        assert m['items']==x['attestation']['items']==list(map(object_sha,x['items'])),name
        for fp in ('script','engine','algorithm','helper','selector','driver','shared_helper'):
            if fp in x['env']:assert x['env'][fp]in set(v['source'].values()),(name,fp)
        out['verified'][name]=dict(n=len(x['items']),sha=digest(dest))
        del x
    print('checked',len(out['verified']),sum(x['n']for x in out['verified'].values()),'items','pending',out['pending'])
    if final:
        assert not out['pending']
        assert out['remote_digest']=='5f40ef037697b7d052c8dd916cfefe292776a0636cd63ca865e9494e61d654d6'
        from verify_storage import verify as storage
        out['storage']=storage()
        previous=json.loads((P/'Checkpoint.json').read_bytes())
        for key,old in previous['runs'].items():
            fresh=v['runs'][key]
            assert old['env']==fresh['env']and old['items']==fresh['items'][:len(old['items'])],key
        out['checkpoint_prefixes_verified']=len(previous['runs'])
        for k in ('data','source'):
            for key,sha in previous[k].items():assert sha==v[k][key]
        for file in ('score_fresh.py','chart_fresh192.labels.json'):
            out['storage']['inputs']['../R5/ChartQA_holdout/'+file]=digest(P.parent/'R5'/'ChartQA_holdout'/file)
        for key in ('HeadE','HeadG','HeadA','HeadB','HeadK','HeadN','HeadM','TightB','TightN','CoupleN','CoupleM','CoupleE','CoupleB'):
            assert out['verified'][key]['n']==192,key
            assert v['logs'][key]['complete'],key
        for tag in 'NMBE':
            key='General'+tag
            assert out['verified'][key]['n']==192 and v['logs'][key]['complete']
            assert json.loads((R/(key+'.json')).read_bytes())['env']['lock']==digest(P/'transfer_lock.json')
            key='Confirm'+tag
            assert out['verified'][key]['n']==96 and v['logs'][key]['complete']
            assert json.loads((R/(key+'.json')).read_bytes())['env']['lock']==digest(P/'threshold.json')
        first=json.loads((P/'receipt_final.json').read_bytes())
        assert digest(P/'receipt_final.json')=='d000d27eaad63328b25dd787d750cde21a8bb0fdd6a6575b41d09c96428752a3'
        for field in ('runs','source','data','models'):
            for k,z in first[field].items():assert v[field][k]==z,(field,k)
        assert set(v['runs'])-set(first['runs'])=={'EdgeA','EdgeG','EdgeK'}
        out['initial_snapshot_runs_verified']=len(first['runs'])
        for tag in 'AGK':
            assert out['verified']['Edge'+tag]['n']==96 and v['logs']['Edge'+tag]['complete']
        for file in ('score_freshdoc.py','doc_fresh96.labels.json','doc_fresh96.zip','doc_fresh96.json'):
            out['storage']['inputs']['../R5/Doc_holdout/'+file]=digest(P.parent/'R5'/'Doc_holdout'/file)
        for name in ('Final1','Compare0','Compare1','Tighter0','Confirm0','Confirm1','General0','General1','Boundary0','Boundary1'):assert v['logs'][name]['complete']
        for path,num in [('panel',16),('phase',32),('performance',16),('late',18),('archive',6),('group_controls',14),('source_confirmation',2),('source_answers',192),('source_files',144),('tight',4),('threshold',8),('transfer',8),('endpoint',7),('endpoint_details',672),('general_controls',40),('error_cases',192),('couple',8),('paired',3),('stability',20),('opportunity',12),('liquid',2)]:
            import csv
            with (R/(path+'.csv')).open(encoding='utf8')as stream:assert len(list(csv.DictReader(stream)))==num,path
        assert out['verified']['ReadB']['n']==out['verified']['IssueB']['n']==144
        for k in ('Doc_test','Chart_test'):
            for f in (P/k).glob('*.labels.json'):out['storage']['inputs'][f.relative_to(P).as_posix()]=digest(f)
        for tag in 'GHKANMBE':
            for key,n in [('Main',192),('Audit',8),('Check',2),('Price',192)]:
                akey=key+('Fix'if tag=='B'else '')+tag
                assert out['verified'][akey]['n']==n,akey
        assert out['verified']['ConvV']['n']==192
        for f in P.glob('*.py'):ast.parse(f.read_text(encoding='utf8'))
        (P/'verified.json').write_text(json.dumps(out,indent=1)+'\n')
        ledger=P/'CHECKSUMS.sha256'
        docs=sorted(p for p in P.rglob('*')if p.is_file()and p!=ledger and '__pycache__'not in p.parts and p.suffix not in ('.pyc','.tmp'))
        ledger.write_text(''.join(digest(p)+'  '+p.relative_to(P).as_posix()+'\n'for p in docs),encoding='utf8',newline='\n')
        assert all(digest(P/n)==h for h,n in (t.split('  ',1)for t in ledger.read_text(encoding='utf8').splitlines()))
        for f in P.glob('*.md'):
            for k in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):
                if not k.startswith(('http://','https://','#')):assert (P/k.split('#')[0]).exists(),(f,k)
        print('ledger',len(docs),digest(ledger))
if __name__=='__main__':run(sys.argv[1],'--final'in sys.argv[2:])