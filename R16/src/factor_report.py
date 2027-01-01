"""Offline supplementary factorial paired checks. Only anonymous parent averages leave the server."""
from pathlib import Path
import sys,json,hashlib
from collections import defaultdict
import numpy as np
from _stat_core import infer
from score16 import read_input,layout
def score(t):
    root=Path('private/factor_'+t)
    info=json.loads(Path('formal/factor_'+t+'.json').read_bytes())
    files=sorted(root.glob('*.json'))
    assert len(files)==96 and info['files']==96
    x,y=read_input(Path('input'),'dev')
    _,parents,strata,sel=layout(x,y)
    ids=[parents[i]for i in sel]
    st=[strata[i]for i in sel]
    acc=defaultdict(lambda:defaultdict(list));orig={}
    for f in files:
        parsed=json.loads(f.read_bytes())
        for j,name in enumerate(parsed['ids']):
            g=x[name];b=g['parent']
            assert b in ids and f.stem==b+'_'+g['vocab']
            fg=g['focus_questions'];ct=[i for i in range(4)if i not in fg]
            target=np.array(y[name]['truth']); rev=target.copy()
            rev[fg]=target[fg[::-1]]
            for a,doc in parsed['arms'].items():
                r=doc['rows'][j]
                p=np.array([s.strip()if stop else ''for s,stop in zip(r['answers'],r['stopped'])])
                correct=(p==target);donor=(p==rev)
                if a=='native':orig[name]=correct
                l=np.array(r['scores'])[fg]
                z=[int(target[k])-5 for k in fg]
                d=((l[0,z[0]]-l[0,z[1]])+(l[1,z[1]]-l[1,z[0]]))/2
                metrics=dict(correct=correct[fg].mean(),foil=donor[fg].mean(),control=correct[ct].mean(),
                    shift=(orig[name]&donor)[fg].mean(),signed_d=d,norm=doc['norm'][j])
                for k,v in metrics.items():acc[a+'_'+k][b].append(v)
    cols={}
    for k,v in acc.items():
        assert all(len(v[b])==8 for b in ids)
        cols[k]=np.array([np.mean(v[b])for b in ids])
    for after,before in [('symbol','person'),('symbol','native'),('person','native'),('both','native'),
                         ('both','person'),('both','symbol'),('foreign_swap','foreign'),('constant','foreign')]:
        for met in ('foil','correct','signed_d','control','shift'):
            cols[after+'-vs-'+before+'_'+met]=cols[after+'_'+met]-cols[before+'_'+met]
    estimates=infer(cols,st,family=(),units_logit={k for k in cols if k.endswith(('_signed_d','_norm'))})
    return dict(tag=t,info=info,n_parents=48,exploratory=True,estimates=estimates,
                parents={k:v.tolist()for k,v in cols.items()},strata=st)
if __name__=='__main__':
    for t in sys.argv[1:]:
        result=score(t)
        with open('formal/factor_analysis_'+t+'.json','x') as f:json.dump(result,f,allow_nan=False)
        print(t,{k:round(m['mean'],4) for k,m in result['estimates'].items() if '_foil'in k and '-vs-'not in k})
