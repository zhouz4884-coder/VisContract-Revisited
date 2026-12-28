"""Freshly build complete files for the frozen confirmation policies. No support is selected on the answer."""
from pathlib import Path
import torch,json,math,numpy as np,hashlib
from adapters3 import a,sha,t
import store_format as fmt
def lock(net):
    origin=Path('WMini/env.json');record=json.loads(origin.read_bytes())
    sch=record['layout'];assert sch['global_set']==[5,11,17,23,29]
    assert net.name_r5=='gemma'and net.L==34
    return dict(**sch,prior=sha(origin),layout_code=sha(__file__),questions=sha('doc_ring96.json'),images=sha('doc_ring96.zip'))
def emit(folder,cache,s,e,start,layout,styles,src):
    N=e-s;assert N==256
    f,ok,_=a.feats(cache,s,e,torch.float32)
    order=a.block(f,ok,[16]).sort().values
    perm=np.random.default_rng(int(src[:16],16)).permutation(N)
    independent=[np.random.default_rng(int(hashlib.sha256((src+'layer'+str(i)).encode()).hexdigest()[:16],16)).permutation(N)for i in range(34)]
    plans={}
    for name in styles:
        method=name.split('_')[0];rows=layout['rows'][method]
        pos=0;plan=[]
        for i,m in enumerate(rows):
            if m==N:idx=None
            elif name.endswith('_ring'):idx=torch.tensor(np.sort(perm[(np.arange(m)+pos)%N]),device='cuda')
            elif name.endswith('_uniform'):idx=torch.tensor(np.sort(independent[i][:m]),device='cuda')
            else:assert m==16;idx=order
            pos+=m
            # Only unthinned layers may reuse memo entries across different policies.
            plan.append(('dense' if idx is None else name,idx))
        plans[name]=plan
    sel=t.times();memo={};out={}
    for name,plan in plans.items():
        out[name]=fmt.save(folder/(name+'.bin'),cache,s,e,start,plan,memo)
        assert out[name]['counts']==layout['rows'][name.split('_')[0]] and out[name]['bytes']<=1944252
    return out,sel