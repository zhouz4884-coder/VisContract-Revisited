"""Immutable reference on the workstation to each file on the GPU host. Recheck the original shard manifests."""
from pathlib import Path
import os,sys,json,hashlib,re,time,platform
def sha(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def take(out):
    d=dict(stamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source={},data={},runs={},models={},logs={},excluded={})
    for p in Path('.').glob('*.py'):
        if p.is_symlink():continue
        d['source'][p.name]=sha(p)
    for f in ('predictions.json','protocol.md','catalog6.json','doc_test96.json','doc_test96.zip','chart_test96.json','chart_test96.zip','pair64.json','pair64.zip',
              '../R5/doc_ring96.zip','../R5/doc_ring96.json','../R5/chart_fresh192.json','../R5/chart_fresh192.zip','第三架构预言.md','延迟提问协议.md','共用缺失.md',
              '强对照.md','只保全局源.md','residual_protocol.md','载体反证.md'):
        d['data'][f]=sha(f)
    for status in Path('models').glob('*/verified.manifest'):
        base=status.parent
        cfg=Path('catalog')/(base.name+'.json')
        assert status.read_text().strip()==sha(cfg)
        ref=json.loads(cfg.read_bytes())
        sizes={k:(base/k).stat().st_size for k in ref['files']}
        assert all(sizes[k]==v['Size']for k,v in ref['files'].items())
        for k,v in ref['files'].items():
            if not k.endswith('safetensors'):assert sha(base/k)==v['Sha256'].lower()
        d['models'][base.name]=dict(metadata=sha(cfg),sizes=sizes,source=ref['repo'])
    for file in sorted(Path('.').glob('*/env.json')):
        folder=file.parent;name=folder.name;docs=sorted(folder.glob('i*.json'))
        if name in ('LateK','LiquidV','TestV'):
            d['excluded'][name]={'partial':len(docs),'reason':'failed before completion; replaced'}
            continue
        assert [x.name for x in docs]==[f'i{j:04d}.json'for j in range(len(docs))]
        d['runs'][name]=dict(env=sha(file),items=[sha(k)for k in docs])
    for f in sorted(Path('.').glob('*.log')):
        lines=f.read_text(errors='replace').strip().splitlines()
        ending=lines[-1]if lines else ''
        terminal=ending.split()[0] if ending else 'none'
        d['logs'][f.stem]=dict(sha=sha(f),complete=terminal in ('finished','completed'),stages=[x.split()[1]for x in lines if x.startswith('stage_end ')])
    with Path(out).open('x')as f:json.dump(d,f,indent=1,ensure_ascii=False)
    print(out,sha(out),len(d['runs']),len(d['models']),len(d['source']))
if __name__=='__main__':take(sys.argv[1])