"""Offline summaries. Only published endpoint counts and anonymised parent contrasts leave the model worker."""
from pathlib import Path
import hashlib,json,sys,os,zipfile,time
import numpy as np
import stats17, summary_heads
from tables17 import digest,dump
def load(f):return json.loads(Path(f).read_bytes())
def emit(f,r):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    data=dump(r).encode()
    if f.exists():assert f.read_bytes()==data
    else:
        with f.open('xb')as w:w.write(data)
def panel(tag,name,out):
    d=Path('out')/tag/name; folder=out/tag/name
    manifest=load(d/'complete.json')
    tr=Path('formal')/(name+'_truth.jsonl')
    p=Path('formal/lock_L.json' if tag=='L'else'formal/lock.json')
    lock=load(p);spec=lock['panels'][name]
    assert manifest['lock']==digest(p) and lock['at']<manifest['first']<=manifest['time']
    assert spec['truth']==digest(tr) and spec['prediction']==manifest['pred']
    for f,h in lock['files'].items():assert digest(f)==h,(f,h)
    assert manifest['sha']==digest(d/'observations.jsonl')
    assert manifest['arms']==spec['arms'] and manifest['n']==spec['n']
    latest=[];avg={};signs=[]
    for file in sorted((d/'rows').glob('*.json')):
        obj=load(file);diag=obj['diag']
        assert diag['sham']==0 and obj['lock']==manifest['lock']
        latest.append(obj['time'])
        signs.append(dict(peak=diag.get('q_rechunk_gap'),top=diag.get('q_rechunk_top_changes'),diff=diag['segment'],sec=diag['sec']))
        for a,t in diag['norm'].items():avg.setdefault(a,[]).append(t)
    assert len(latest)==manifest['n']
    rec=list((d/'repeats').glob('*.json'))
    assert len(rec)==len(latest[::8])
    for f in rec:
        z=load(f)
        assert z['file']==digest(d/'rows'/f.name) and z['n']==36*len(manifest['arms'])
    manifest.update(replay_parents=len(rec),rerun=sum(load(f)['n'] for f in rec),normalized_motion={k:float(np.mean(a))for k,a in avg.items()},
        recorded_variants=len(latest)*108*len(manifest['arms']),same_source_peak=0,
        max_rechunk_gap=max([r['peak']for r in signs if r['peak'] is not None]or[None]),
        rechunk_top_changes=sum(r['top']or 0 for r in signs),max_segment_cache_change=max([r['diff'] for r in signs if r['diff'] is not None]or[None]),
        seconds=sum(r['sec'] for r in signs))
    emit(folder/'audit.json',manifest)
    s,c=stats17.evaluate(tr,d/'observations.jsonl')
    emit(folder/'summary.json',s);emit(folder/'contrasts.json',c)
    print(tag,name,len(latest),'ok',flush=True)
    if '10'in spec['arms']:
        s,c=summary_heads.evaluate(d,tr)
        emit(folder/'heads.json',s);emit(folder/'heads_parents.json',c)
def extra(t,dst):
    here=Path('private/strength_'+t)
    truth=Path('formal/deep_truth.jsonl')
    raw=Path('private')/('nons_'+t+'.jsonl')
    records=[];ratio=[];missing=0;total=0;obs=[]
    for row in map(json.loads,truth.open()):
        orig=load('out/'+t+'/letter/rows/'+row['pid']+'.json')
        ref=load(here/(row['pid']+'.json'))
        obs.extend([r for r in orig['obs'] if r['arm']in ('00','Wnative','10','11','norm','Vone')])
        obs.extend(ref['obs'])
        records.append([ref['mean'],ref['base'],ref['frozen']])
        ratio+=ref['ratios'];missing+=ref['missing'];total+=len(ref['source_ratios'])
    if not raw.exists():raw.write_text(''.join(dump(k)+'\n'for k in obs))
    s,c=stats17.evaluate(truth,raw)
    s.update(matched_control=dict(nonself_norm_target_frozen=np.mean(records,0).tolist(),
        norm_ratio_quantiles=np.quantile(ratio,[0,.05,.5,.95,1]).tolist(),missing_perlayer=int(missing),
        nonzero_targets=total))
    emit(dst/t/'nonself/summary.json',s);emit(dst/t/'nonself/contrasts.json',c)
def export(dest):
    for tag in 'QEL':
        assert Path('formal/'+tag+'.sealed').is_file()
    for tag in 'QEL':
        file=Path('formal/'+tag+'.sealed')
        seal=load(file)
        for name in seal['panels']:
            if not (dest/tag/name/'sealed.json').is_file():
                panel(tag,name,dest)
                emit(dest/tag/name/'sealed.json',dict(receipt=digest(file)))
        queue=Path('runtime/queue_'+tag+'_a')
        emit(dest/tag/'cost.json',dict(tag=tag,end=seal['time'],jobs={f.stem:load(f) for f in queue.glob('*.done')}))
    print('all registered panels scored',flush=True)
if __name__=='__main__':
    dest=Path('private')/sys.argv[1]
    if sys.argv[2]=='primary':export(dest)
    elif sys.argv[2]=='supp':
        for tag in 'QEL':
            extra(tag,dest)
            emit(dest/tag/'anchor.json',load('formal/anchor_'+tag+'.json'))
    else:raise ValueError()
    with zipfile.ZipFile(str(dest)+'.zip','x',zipfile.ZIP_DEFLATED,compresslevel=7)as pack:
        for f in sorted(dest.rglob('*.json')):pack.write(f,f.relative_to(dest))
    print('sha256',digest(str(dest)+'.zip'))
