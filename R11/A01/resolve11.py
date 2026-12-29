"""Resolve the paired kernel sensitivity before the locked two estimators. Offline, no label reader."""
from evidence11 import *
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import stat11 as main,stat11_gap,second11b
def compare_paths(data,folder):
    checks=main.triggers(data)
    assert not checks['missing']
    extra=[];supp=[]
    # Apply the same thresholds to the frozen within-group reconstruction controls.
    for cell,v in data['units'].items():
        for panel in ['A150','A22']:
            for name in plan(cell)['panels'][panel]['K']:
                for other in ['-C','AVG1','ORACLE','IP1','CONST1']:
                    if other not in v['U'][name]:continue
                    for anchor in ('0','C'):
                        a,b=[np.asarray(v[store][name][other])-np.asarray(v[store][name][anchor])for store in ('U','single')]
                        items=main._trigger_record(a,b,cell,panel,name+'_'+other+'_vs_'+anchor)
                        supp+=items
                        if any(e['trigger']for e in items):extra.append((cell,panel))
    verdict={}
    for label,enabled in [('fixed_batch',False),('single',True)]:
        temp=dict(data,units={k:dict(u,override={p:enabled for p in ['A150','A22']})for k,u in data['units'].items()})
        result=second11b.frame(temp,second11b.read_lock(),full=False)
        verdict[label]=dict(status=result['verdict'],flags=result['flags'],primary={i:v['mean']for i,v in result['primary'].items()})
    switch=verdict['fixed_batch']['status']!=verdict['single']['status']
    if switch:extra.extend((cell,'A150')for cell in data['units'])
    extra=sorted(set(extra))
    overrides=sorted(set(extra)|{tuple(x)for x in checks['expand']})
    for cell,panel in overrides:data['units'][cell]['override'][panel]=True
    data['verdict_changed']=[list(z)for z in extra]
    write(folder/'kernel_check.json',dict(initial=checks,auxiliary=supp,switch=switch,overrides=overrides,sensitivity=verdict))
    write(folder/'effective.json',data)
    return data
def resolve(inp,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    data=compare_paths(rd(inp),folder)
    a=main.run(data,dest=folder/'stat11')
    assert not a['replay']['unresolved']
    print(a['verdict'],a['flags'],flush=True)
    b=second11b.run(rd(folder/'effective.json'),dest=folder/'second11',first=a)
    print('paired agreement',b['agreement']['max_abs'],flush=True)
    stat11_gap.run(data,out=folder/'gaps',stats=a)
    res={k:a[k]for k in ('verdict','flags','gate_details','routes','signals','seed','family','draws','blind_inference','primary')}
    res.update(agreement=b['agreement']['max_abs'],effective_sha=H(folder/'effective.json'),prediction_lock=H('predictions.full.lock.json'))
    write(folder/'decision.json',res)
    return res
if __name__=='__main__':resolve(sys.argv[1],sys.argv[2])
