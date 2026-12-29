"""R11 retrospective inventory. Only the specific published R10 tables and locks are read.
python -B audit_r10.py /path/to/VisContract-Revisited
The defaults target 10c6595303d492efef93ce4e884d98bd44a04274. No model access.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from r11_reference import make_panels, canonical

def run(root):
    if (root/'R10').is_dir():
        root = root/'R10'
    root=root.resolve()
    def read(key):
        path=(root/key).resolve(strict=True)
        if path != root/key:
            raise ValueError(f'nonliteral record {key}')
        return path
    def table(key):
        return pd.read_csv(read('measurements/'+key), encoding='utf-8-sig')
    def getlock(tag, rate):
        return json.loads(read(f'results/Risk{tag}/{rate}/pool.lock.json').read_text(encoding='utf-8-sig'))
    q=table('final/b_quality.csv')
    assert len(q)==27552 and q.j.nunique()==q.parent.nunique()==48
    assert q.groupby('j').parent.nunique().eq(1).all()
    assert np.allclose(q.U,np.minimum(q['first'],q['second']))
    curves=table('final/b_curves.csv')
    ix=np.random.default_rng(6122811).integers(48,size=(50000,48))
    def stats(d):
        assert d.shape==(48,) and np.isfinite(d).all()
        return dict(mean=float(d.mean()),lo_hi=np.quantile(d[ix].mean(1),[.025,.975]).tolist(),
                    positive=int((d>0).sum()),negative=int((d<0).sum()),ties=int((d==0).sum()))
    def matrix(lock,name):
        m=lock['meta']
        h=canonical(lock['layouts'][name])
        z=q[(q.model==m['tag']) & (q.codec==m['codec']) & (q.rate==m['rate']) & (q.layout==h)]
        return z.pivot(index='j', columns='deployment',values='U').reindex(range(48))
    z=table('final/qwen/parents.csv')
    z1=z.drop_duplicates('j')
    assert z.groupby('j').N.nunique().eq(1).all() and len(z1)==48
    result=dict(repository='zhouz4884-coder/VisContract-Revisited',ref='10c6595303d492efef93ce4e884d98bd44a04274',
                scope='R10 old DEV, descriptive paired percentiles, 50000 draws seed 6122811. Layout construction uses CAL curves only. No R11 GPU measurement.',
                b_quality_rows=len(q),geom_models=sorted(table('geometry/summary.csv').model.unique().tolist()),
                qwen_N=[int(z1.N.min()),float(z1.N.mean()),int(z1.N.max())],
                qwen_delta_column='signed mRoPE position offset, see qq10_interface.md. Visual logit shift is unobserved here.',
                qwen={},rtn={},panels={})
    bat=q[(q.model=='Q') & (q.codec=='rot')]
    single=table('final/qwen/averages.csv')
    for b in [1.25,1.5]:
        p=getlock('Q',b)
        m=p['meta']
        assert m['glob']==list(range(28)) and m['width']==[1]*28
        sub=dict(units=m['cap'],uniform_required=84,batched={},cache_single={})
        for name in (['CF_LS','CF_IP','Q_swap'] if b==1.25 else ['CF_LS','CF_IP','K2V1','K1V2']):
            y=matrix(p,name)
            r=dict(observed_per_rule=y.count().to_dict(),U=y.mean().to_dict())
            if y.empty or not len(y.columns):
                r['status']='no deployment row'
            else:
                assert y.notna().all().all()
                for g in ['IP','CONST12']:
                    if g in y:
                        r[g+'_minus_LS']=stats((y[g]-y.LS).to_numpy())
            sub['batched'][name]=r
            k=single[(single.group=='ALL') & (single.rate==b) & (single.name==name) & single.branch.isin(['cache00','cache11'])]
            if not k.empty:
                sub['cache_single'][name]=k.set_index('branch').U.to_dict()
        sub['CF_LS_K1_count']=sum(k==1 for k,v in p['layouts']['CF_LS'])
        sub['BF16']=float(bat[(bat.deployment=='BF16') & (bat.rate==b)].U.mean())
        result['qwen'][str(b)]=sub
    assert result['qwen']['1.5']['batched']['K1V2']['observed_per_rule']=={}
    for src in ['RTB2','RTM']:
        p=getlock(src,1.5)
        y=matrix(p,'CF_RTN')
        result['rtn'][src]=dict(raw=float(y.RTN.mean()),shift=float(y.SHIFT.mean()),
                               diff=stats((y.SHIFT-y.RTN).to_numpy()),
                               global_K=[p['layouts']['CF_RTN'][i][0] for i in p['meta']['glob']])
    us={}
    for name in ['K1V2','K2V1','J']:
        us[name]=np.mean([matrix(getlock(m,1.5),name)[['LS','IP']].to_numpy() for m in 'BENM'],axis=0)
    d=us['K2V1']-us['K1V2']
    result['gemma150']=dict(mean_LS_IP={k:v.mean(0).tolist() for k,v in us.items()},
                            LS=stats(d[:,0]),IP=stats(d[:,1]),interaction=stats(d[:,0]-d[:,1]),
                            J_minus_K2V1_IP=stats(us['J'][:,1]-us['K2V1'][:,1]))
    # No DEV scores inform this stage. Overlap checks only compare layout IDs after constructing all plans.
    for src in ['B','E','N','M','Q','RTB2','RTM']:
        p=getlock(src,1.5)
        m=p['meta']; tag,codec=m['tag'],m['codec']
        v=curves[(curves.model==tag)&(curves.codec==codec)&(curves.condition=='CF') &
                 (curves.rule==('LS' if codec=='rot' else 'RTN'))]
        n=len(m['width'])
        assert len(v)==n*25*12 and not v.duplicated(['s','k','v','j']).any()
        vals=v.sort_values(['s','k','v','j']).loss.to_numpy().reshape(n,25,12).mean(-1)
        plans=make_panels(tag,m['width'],m['glob'],vals)
        seen=set(q[(q.model==tag) & (q.codec==codec)].layout)
        for item in plans.values():
            item['n_actions']=len(item['plans'])
            item['layout_ids_already_in_r10']=[a['sha'] for a in item['plans'] if a['sha'] in seen]
        result['panels'][src]=plans
    result['panels']['RTQ']='Need new CAL12 CF_RTN at this architecture, no substitution.'
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('repo',type=Path)
    print(json.dumps(run(ap.parse_args().repo),indent=2,allow_nan=False))
