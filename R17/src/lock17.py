"""Lock model-independent predictions before controlled model runs."""
from tables17 import *
from support17 import inputs
from case17 import PANELS
import time,sys
from pathlib import Path
def rd(p):return json.loads(Path(p).read_text())
def pin(f,a):
    with Path(f).open('x')as y:json.dump(a,y,indent=2)
def spec(tag):
    root=Path('runtime/queue_'+tag+'_a')
    env=rd(root/'env.json')
    match=rd('protocol/backbone.json')[tag]
    assert all(env[k]==match[k]for k in ('tr','source','torch','eos','slots'))
    for j in ((0,1,2,3,4,5)if tag!='L'else (0,1,2,3,4)):
        assert rd(root/(str(j)+'.done'))['status']=='ok'
    choice=rd('runtime/cal_'+tag+'.json')
    val=rd('runtime/tokens_'+tag+'_b.json')
    assert all(not d['errors']for d in val.values())
    for label,d in val.items():assert d['count']==len(inputs(label))
    return dict(model=tag,layer=choice['layer'],heads=choice['heads'],controls=choice['control'],
        n=choice['n'],r=choice['r'],w=choice['w'],sigma=rd('runtime/power_'+tag+'.json')['sigma'],
        refs={f:digest(f) for f in ['runtime/cal_'+tag+'.json','runtime/power_'+tag+'.json','runtime/tokens_'+tag+'_b.json']},
        env=env,dimensions={k:[min(v['lengths']),max(v['lengths']),v['count']] for k,v in val.items()})
def lock():
    refs=rd('protocol/backbone.json')
    assert Path('runtime/weights.txt').read_text().splitlines()==sum([refs[t]['weights']for t in 'QEL'],[])
    manifest=rd('input_b/manifest.json')
    for f,h in manifest.items():assert digest('input_b/'+f)==h
    assert digest('private/natural/panels.jsonl')=='a52ad409b5d84244ee8076078842c34cd2609066fe23fb3c093928f97e578201'
    plan={}
    for panel,arms in PANELS.items():
        facts=inputs(panel)
        p='formal/'+panel+'_prediction.jsonl'
        y='formal/'+panel+'_truth.jsonl'
        assert len(Path(p).read_text().splitlines())==len(facts)==len(Path(y).read_text().splitlines())
        plan[panel]=dict(arms=arms,n=len(facts),prediction=digest(p),truth=digest(y))
    result=dict(version='R17.1',at=time.time(),seed=SEED,models={t:spec(t)for t in 'QE'},
        external='Llama-3.1-8B-Instruct: all nonvisual panels, same selection rule, no efficacy-based selection',
        files={f.as_posix():digest(f)for p in ['src','protocol'] for f in sorted(Path(p).glob('*')) if f.is_file()},panels=plan,
        material=manifest,real_digest=digest('private/natural/panels.jsonl'),
        rules=rd('protocol/rules.json'))
    pin('formal/lock.json',result)
def extend():
    check=rd('formal/lock.json')
    for p,h in check['files'].items():assert digest(p)==h,p
    check['models']={'L':spec('L')}
    check['parent']=digest('formal/lock.json');check['at']=time.time()
    pin('formal/lock_L.json',check)
if __name__=='__main__':
    if len(sys.argv)==1:lock()
    else:extend()
