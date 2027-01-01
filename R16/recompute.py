"""Reproduce R16 task, prediction and secondary paired intervals without any model or individual answer."""
import os
for v in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[v]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from _stat_core import infer,PRIMARY
def rd(p):return json.loads(p.read_bytes())
def verify(data,meta,family,equiv=()):
    cols=data['columns']
    v=infer(cols,data['strata'],family=family,equivalence=equiv)
    for k,a in v.items():
        b=meta[k]
        for field in ('mean','se','interval','ci95','positive','negative','zero'):
            if not np.allclose(a[field],b[field],atol=1e-10,rtol=0):raise ValueError((k,field,a[field],b[field]))
        for field in ('direction','degenerate','equivalent_2pp'):
            assert a.get(field)==b.get(field),(k,field)
        assert np.allclose(a['stratified']['interval'],b['stratified']['interval'],atol=1.e-10)
    return len(v)
def main():
    assert __debug__
    alln=0;panels=0
    for t in 'QEL':
        base=ROOT/'results'/t
        for path in sorted(base.glob('*/contrasts.json')):
            panel=path.parent
            x=rd(path);summary=rd(panel/'primary.json')
            n=summary['n_parents']
            assert n==len(x['task']['strata'])
            params=summary['estimates']
            eq=set(params).intersection({'H3_G','Row_minus_C4'})
            alln+=verify(x['task'],params,PRIMARY,eq)
            ref=rd(panel/'reference.json')['estimates']
            for k,entry in ref.items():
                assert np.allclose(entry['interval'],params[k]['interval'],atol=1e-10)
                assert abs(entry['mean']-params[k]['mean'])<1.e-10
            pred=rd(panel/'prediction.json')
            alln+=verify(x['prediction'],pred['estimates'],tuple(pred['family']))
            if (panel/'deep_contrasts.json').is_file():
                alln+=verify(rd(panel/'deep_contrasts.json'),rd(panel/'secondary.json')['deep']['estimates'],())
            print(t,panel.name,n,*(f"{100*params[k]['mean']:+.3f}"for k in PRIMARY))
            panels+=1
        rec=rd(base/'receipt.json')
        assert all(r['before_outcome'] for r in rec['sources'].values())
        recovery=rd(ROOT/'formal'/f'recovery_{t}.json')
        alln+=verify(dict(columns=recovery['parents'],strata=recovery['strata']),recovery['estimates'],())
        post=ROOT/'formal'/f'factor_analysis_{t}.json'
        if post.exists():
            f=rd(post)
            alln+=verify(dict(columns=f['parents'],strata=f['strata']),f['estimates'],())
    assert panels==11
    print('verified',panels,'panels;',alln,'parent-level estimates')
if __name__=='__main__':main()
