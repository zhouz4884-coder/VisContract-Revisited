"""Final local integrity and assertion checks. No GPU, model, access token or network required."""
from pathlib import Path
import sys,json,hashlib,ast,re,collections
from probe_summary import R,P,j,sha
import numpy as np,pandas as pd
def check(epoch):
    v=j(epoch+'_verified')
    snapshot=json.loads((P/(epoch+'.json')).read_bytes())
    assert sha(P/(epoch+'.json'))==v['server'] and not v['pending']
    required={}
    for stage in ('Cal','Val','Chart','Task','Patch','Flow','Cover','Precision','Reverse','Robust'):
        required[stage]=set('Q3ILPHG')
    for stage in ['Row','Post','Code']:required[stage]=set('Q3ILHG')
    required['Source']=set('Q3IPHG')
    required['Gain']=required['Tune']=required['Edge']=set('Q3LG')
    # The fourth edge test uses H and not 3.
    required['Edge']=set('QHLG')
    targets={s+t for s,tags in required.items()for t in tags}
    targets.update(('SourceFixL','AuditG','ExactG','ExactF','PhaseG','PhaseH','SingleG','RouteFixG','ProjectG','ReplayG','LowG','ConfirmG','SeedG','WRing','RRing','JointG'))
    assert set(v['stages'])==targets, (targets-set(v['stages']),set(v['stages'])-targets)
    assert set(v['files'])=={'G','Q','3','L','Mini','Final'}
    for name,rec in v['stages'].items():assert sha(R/(name+'.json'))==rec['raw']
    for name,rec in v['files'].items():assert sha(R/('Files'+name+'.json'))==rec['raw']
    for x in P.glob('*.py'):ast.parse(x.read_text(encoding='utf-8-sig'),filename=x.name)
    inputs={}
    for folder,base in [('Doc_holdout','doc_fresh96'),('ChartQA_holdout','chart_fresh192'),('Doc_phase','doc_phase96'),('Doc_ring','doc_ring96'),('ChartQA','chartqa_val128')]:
        for ext in ('.json','.zip'):
            name=base+ext
            if folder=='ChartQA'and ext=='.json':name='chart128.json'
            f=P/folder/name
            assert sha(f)==snapshot['input'][name],name
            inputs[name]=sha(f)
    duplicates=[]
    for name in ('Q','3','L','I','G','H'):
        x=j('Row'+name)
        assert len(x['items'])==288 and all(i['control'] for i in x['items'])
        assert len({i['qid']for i in x['items']})==288
        duplicates.append({(i['qid'],i['src'])for i in x['items']})
        assert duplicates[0]==duplicates[-1]
    assert len(j('FilesFinal')['items'])==96
    fp=j('FilesFinal')['items']
    assert all(u['cost']['global5_ring']['bytes']==1944252 for u in fp)
    assert all(y['native'] for x in fp for y in x['rows'])
    for f in P.glob('*.md'):
        for dest in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf-8')):
            if not dest.startswith(('http://','https://','#')):assert (P/dest.split('#')[0]).exists(),(f.name,dest)
    final=dict(server=v['server'],server_time=snapshot['generated'],local_raw=len(targets),stage_items=sum(x['n'] for x in v['stages'].values()),
      source_code=len(v['scripts']),file_cohorts={k:q['pages']for k,q in v['files'].items()},fresh_inputs=inputs,
      excluded=snapshot.get('excluded_partial'),documents=sorted(f.name for f in P.glob('*.md')))
    print({k:y for k,y in final.items()if k not in ('fresh_inputs','documents','excluded')})
    (P/'verification.json').write_text(json.dumps(final,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    included=[p for p in sorted(P.rglob('*')) if p.is_file() and p.name!='CHECKSUMS.sha256' and '__pycache__'not in p.parts and p.suffix.lower() not in {'.pyc','.pyo'}]
    text=''.join(sha(f)+'  '+f.relative_to(P).as_posix()+'\n'for f in included)
    (P/'CHECKSUMS.sha256').write_text(text,encoding='utf-8',newline='\n')
    for line in (P/'CHECKSUMS.sha256').read_text(encoding='utf-8').splitlines():
        h,n=line.split('  ',1);assert sha(P/n)==h,n
    print('verified',len(included),'files, ledger',sha(P/'CHECKSUMS.sha256'))
if __name__=='__main__':check(sys.argv[1])