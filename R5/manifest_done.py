"""Read-only stage receipt. Hash stored JSON blobs, input archives, and source using canonical JSON for aggregate comparison."""
from pathlib import Path
import sys,json,hashlib,re,time,os,platform
def sha(f):
    h=hashlib.sha256()
    with f.open('rb')as b:
        for x in iter(lambda:b.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def jsonsum(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()
def j(path):return json.loads(path.read_bytes())
def main():
    out=Path(sys.argv[1]);assert not out.exists()
    files=['../vo32.zip','../two32.json','../vo27.zip','../two27.json','../textvqa_dev48.zip','../text48.json',
     '../R4/info_dev48.zip','../R4/info48.json','chartqa_val128.zip','chart128.json','../R4/docnew_confirm72.zip',
     '../R4/new72.json','../textvqa_confirm96.zip','../text96.json','doc_fresh96.zip','doc_fresh96.json','doc_phase96.zip','doc_phase96.json','doc_ring96.zip','doc_ring96.json','chart_fresh192.zip','chart_fresh192.json']
    r=dict(generated=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source={f.name:sha(f)for f in sorted(Path('.').glob('*.py'))},input={f:sha(Path(f))for f in files},
        runs={},stages={},locks={},writers={},readers={})
    for f in sorted(Path('.').glob('*.log')):
        if not re.fullmatch(r'(Run|W|R|Next|Audit|Diag|Edge|Row|Count|Fix|Tune|Gain|Project|Replay|Low|Joint|Confirm|Seed|WRing|RRing|Exact|RouteFix|Phase|Single)[A-Za-z0-9_]+',f.stem):continue
        d=Path(f.stem)
        if 'Next' in f.stem or not d.exists():continue
        lines=f.read_text().splitlines();final=lines[-1] if lines else ''
        if not final.startswith(('finished','completed')):continue
        r['runs'][f.stem]=dict(outcome=final,stages=[q for q in lines if q.startswith('stage_end ')],log_hash=sha(f))
    for x in sorted(Path('.').glob('*/env.json')):
        d=x.parent;name=d.name
        if re.fullmatch(r'W(?:[Q3LIGH]|Mini|Final)',name):
            if name not in r['runs']:continue
            files=sorted(d.glob('p*/page.json'))
            r['writers'][name]=dict(env=sha(x),n=len(files),evidence=[dict(page=sha(y),ref=sha(y.with_name('reference.json')))for y in files])
        elif re.fullmatch(r'R(?:[Q3LIGH]|Mini|Final)',name):
            if name not in r['runs']:continue
            files=sorted(d.glob('i*.json'));r['readers'][name]=dict(env=sha(x),n=len(files),items=[sha(y)for y in files])
        elif name in ('WRing','RRing') or re.fullmatch(r'(Cal|Val|Task|Chart|Patch|Cover|Flow|Reverse|Precision|Post|Source|Code|Robust|Edge|Row|Count|Tune|Gain|Project|Replay|Low|Joint|Confirm|Seed|WRing|RRing|Exact|RouteFix|Phase|Single|SourceFix|Audit)[Q3LHIGPF]',name):
            if name=='SourceL' and Path('SourceFixL').is_dir():
                r['excluded_partial']=dict(name=name,items=len(list(d.glob('i*.json'))),script=j(x)['script'],reason='see SourceFixL')
                continue
            files=sorted(d.glob('i*.json'));vv=[j(y)for y in files]
            assert [y.name for y in files]==[f'i{i:04d}.json'for i in range(len(files))]
            r['stages'][name]=dict(n=len(files),env=sha(x),items=jsonsum(vv))
            if name.startswith('Cal'):
                a=d/'choice.json';v=j(a)
                assert all(sha(d/y)==h for y,h in v['source'].items()if y!='choice.json')
                r['locks'][name[-1]]=dict(file=sha(a),body=v)
    for run,dest in [('BuildProj','ProjectG'),('ReadProj','ReplayG')]:
        f=Path(run+'.log')
        assert f.read_text().strip().endswith('completed 384')
        r['runs'][dest]=dict(outcome='completed 384',stage_launcher=run,log_hash=sha(f))
    with out.open('x')as f:json.dump(r,f,indent=1)
    print(out.name,sha(out),len(r['stages']),len(r['writers']),len(r['readers']),len(r['runs']))
if __name__=='__main__':main()