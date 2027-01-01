"""R16 primary endpoints. One input file per model, modality and split.
Input jsonl schema in R16_Goal.zh.md. Reads only the six core arms. No raw labels
belong in the prediction process. Requires complete matched blocks.
"""
import argparse, hashlib, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from r16_math import cycle_margins

CORE=('N','W0','Kswap','Vswap','A','G')
def lines(path):
    with path.open('r',encoding='utf8') as f:
        for row in f:
            if row.strip():yield json.loads(row)

def assemble(root,split,file):
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    assert manifest==json.loads(Path(__file__).with_name('expected_manifest.json').read_text())
    src={}
    for kind in ['inputs','truth']:
        p=root/(split+'_'+kind+'.jsonl')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['files'][p.name]['sha256']
        src[kind]={x['id']:x for x in lines(p)}
    items=src['inputs']; truth=src['truth']
    assert set(items)==set(truth)
    runs=defaultdict(dict);groups=set()
    for row in lines(file):
        key=row['id']; arm=row['arm']
        if arm not in CORE:continue
        assert key in items and arm not in runs[key]
        groups.add((row['model'],row['modality'],row['run_id']))
        assert row['status']=='ok'
        runs[key][arm]=row
    assert len(groups)==1 and set(items)==set(runs)
    out=defaultdict(list)
    for key,x in items.items():
        assert set(runs[key])==set(CORE)
        y=truth[key]
        i,j=x['focus_questions']
        tar=np.asarray(y['truth'])
        assert set(tar)==set('5678')
        donor=tar.copy();donor[[i,j]]=tar[[j,i]]
        a,c=[int(v)-5 for v in tar[[i,j]]]
        if y['sign']==-1:a,c=c,a
        cell={'align':int(y['sign']>0)}
        for arm,row in runs[key].items():
            assert len(row['answers'])==len(row['stopped'])==4
            assert all(type(v)==bool for v in row['stopped'])
            assert all(type(v)==str for v in row['answers'])
            text=np.asarray([t.strip() for t in row['answers']])
            stopped=np.asarray(row['stopped'])
            z=np.asarray(row['scores'],float)
            assert z.shape==(4,4) and np.isfinite(z).all()
            good=(text==tar)&stopped
            rev=(text==donor)&stopped
            cell[arm]=float(good[[i,j]].mean())
            cell[arm+'_other']=float(np.delete(good,[i,j]).mean())
            cell[arm+'_donor']=float(rev[[i,j]].mean())
            du=z[i,a]-z[i,c];dv=z[j,a]-z[j,c]
            cell[arm+'_signed_d']=float(y['sign']*(du-dv)/2)
            cell[arm+'_signed_min']=float(y['sign']*(du-dv)/2-abs(du+dv)/2)
            m,g=cycle_margins(z[:,np.asarray(tar,dtype=int)-5])
            cell[arm+'_sep']=float(m<=0<g)
        out[x['parent']].append(cell)
    assert all(len(v)==8 for v in out.values())
    return sorted(groups),out

def endpoints(block):
    def avg(name,a=None):
        v=[z[name]for z in block if a is None or z['align']==a]
        if len(v)!=(8 if a is None else 4):raise ValueError("unbalanced block")
        return float(np.mean(v))
    w=lambda a:avg('N',a)-avg('W0',a)
    ga=lambda a:avg('G',a)-avg('A',a)
    ret={'H1_W':w(0)-w(1),
         'H2_K':avg('Kswap_donor')-avg('Vswap_donor'),
         'H3_G':ga(1),
         'W_conflict':w(0),'W_agree':w(1),
         'K_Baseline':avg('Kswap_donor')-avg('N_donor'),
         'K_minus_V_other':avg('Kswap_other')-avg('Vswap_other'),
         'T_V_minus_K':avg('Vswap_signed_d')-avg('Kswap_signed_d'),
         'GA_conflict':ga(0),'GA_all':ga(None),
         'AN_agree':avg('A',1)-avg('N',1),
         'GN_agree':avg('G',1)-avg('N',1),
         'AN_conflict':avg('A',0)-avg('N',0),
         'GN_conflict':avg('G',0)-avg('N',0)}
    return ret

def evaluate(out,draws=50000,seed=105611):
    # Each parent includes all eight symbol/label counterfactuals.
    rows=[endpoints(out[p]) for p in sorted(out)]
    names=list(rows[0])
    x=np.array([[r[n]for n in names]for r in rows])
    n=len(rows);rng=np.random.default_rng(seed)
    estimates=[]
    for start in range(0,draws,250):
        k=min(draws-start,250)
        estimates.append(x[rng.integers(n,size=(k,n))].mean(1))
    b=np.concatenate(estimates,axis=0)
    res={}
    for j,name in enumerate(names):
        alpha=.05/3 if name.startswith('H') else .05
        v=x[:,j]
        se=float(v.std(ddof=1)/np.sqrt(n))
        q=np.quantile(b[:,j],[alpha/2,1-alpha/2])
        res[name]=dict(mean=float(v.mean()),se=se,interval=q.tolist(),coverage=1-alpha,
             positive=int((v>0).sum()),zero=int((v==0).sum()),negative=int((v<0).sum()),
             degenerate=bool(se==0. or q[0]==q[1]))
    return dict(n_parents=n,draws=draws,seed=seed,estimates=res,
        units='Fractions for accuracy differences; logit for T_V_minus_K. Descriptive except H1-H3 on primary sample.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not use python -O')
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('split',choices=['cal','dev','xfer'])
    p.add_argument('observations',type=Path)
    a=p.parse_args()
    g,obs=assemble(a.root,a.split,a.observations)
    print(json.dumps(dict(group=g[0],split=a.split,**evaluate(obs)),indent=2,allow_nan=False))
