"""Offline scoring: enforce completeness and source seals before joining truth."""
import os,json,sys,subprocess,time,hashlib
from pathlib import Path
from freeze16 import ROOT,STEPS,CORE,DEEP,STRONG,sha,write,rd
def checks(panel,split):
    count=2*{'dev':192,'xfer':96,'cal':24}[split]
    assert rd(panel/'core.complete')['count']==rd(panel/'predict.complete')['count']==count
    be=rd(panel/'before.json')
    assert sha(panel/'predictions.lock.jsonl')==be['pred']
    sources=be['source']
    assert len(sources)==count
    for key,value in sources.items():
        assert value==sha(panel/'source'/key)
        assert rd(panel/'source'/key)['done']<=be['locked']<rd(panel/'main'/key)['done']
    assert sum(1 for _ in (panel/'predictions.lock.jsonl').open())==min(count,96)*4
def call(s,args,loc):
    cmd=[sys.executable,'-B',str(Path('src')/s)]+[str(f)for f in args]
    with Path(loc).open('xb')as fp:subprocess.run(cmd,stdout=fp,check=True)
def stage(root,split,v,cal,paired,version):
    panel=root/f'{split}_{v}'
    checks(panel,split)
    target=root/version/panel.name;target.mkdir(parents=True,exist_ok=True)
    args=['input',split,panel];arg2=['--output',target]
    extra=['--paired',paired/panel.name]if paired else []
    if not (target/'primary.json').exists():
        call('score16.py',args+arg2+extra,target/'stats.log')
    if not (target/'reference.json').exists():
        call('../protocol/r16_score.py',args[:2]+[panel/'observations.jsonl'],target/'reference.json')
    mine=rd(target/'primary.json')['estimates'];ref=rd(target/'reference.json')['estimates']
    for k,r in ref.items():
        assert abs(r['mean']-mine[k]['mean'])<1e-11
        assert max(abs(a-b)for a,b in zip(r['interval'],mine[k]['interval']))<1e-11
    if not (target/'prediction.json').exists():
        call('evalpred16.py',args+[cal/('cal_'+v)]+arg2,target/'forecast.log')
    if not (target/'diag_summary.json').exists():
        call('diagscore16.py',args+arg2,target/'diag.log')
    print('scored',panel,flush=True)
def variants(root,split,vnames,version):
    orig=root/(split+'_text')
    target=root/version/(split+'_extra');target.mkdir(parents=True,exist_ok=True)
    if not (target/'observations.jsonl').exists():os.link(orig/'observations.jsonl',target/'observations.jsonl')
    if not (target/'variants.jsonl').exists():
        tmp=target/('tmp'+str(os.getpid()))
        with tmp.open('xb')as f:
            for v in vnames:
                path=root/(split+'_'+v)
                if (path/'variants.jsonl').exists():data=path/'variants.jsonl'
                else:data=path/'observations.jsonl'
                assert data.is_file(),data
                f.write(data.read_bytes())
        os.link(tmp,target/'variants.jsonl');tmp.unlink()
    if not (target/'extra.json').exists():
        call('extra16.py',['input',split,target,'--baseline'],target/'extra.log')
def gate(t):
    d=Path('out/formal_'+t+'/dev_text')
    checks(d,'dev')
    by={}
    assert rd(d/'repeat.complete')['all_arms']==384*40
    for r in map(json.loads,(d/'observations.jsonl').open()):
        if r['arm']in ('N','A','G','C4'):
            by.setdefault(r['id'],{})[r['arm']]=[r['answers'],r['stopped']]
    assert len(by)==1536 and all(len(v)==4 for v in by.values())
    ok=any(a!=one['N']for one in by.values()for a in one.values())
    return dict(model=t,any_output_change=ok,n=len(by))
def main(t,version):
    root=Path('out/formal_'+t);cal=Path('out/cal2_'+t)
    panels=[('dev','text'),('xfer','text'),('xfer','reword')]+([('xfer','image')]if t!='L' else [])
    for s,v in panels:checks(root/(s+'_'+v),s)
    for s,v in panels:
        stage(root,s,v,cal,Path('out/formal_Q')if t!='Q' else None,version)
    vs=['askp','askv','pad','indent','repeat','newdigits','explicit']
    if (root/'dev_bridge/variants.jsonl').exists():vs.append('bridge')
    variants(root,'dev',vs,version)
    variants(root,'xfer',['reword']+(['image','image_askp','blank','blank_askp','full'] if t!='L'else []),version)
    write(root/version/'scored.json',{'tag':t,'at':time.time()})
if __name__=='__main__':
    os.chdir(ROOT)
    if sys.argv[1]=='gate':print(gate(sys.argv[2]))
    else:main(*sys.argv[1:])
