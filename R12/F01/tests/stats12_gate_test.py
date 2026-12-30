"""R12 CPU tests. Use only the supplied synthetic appendix and artificial vectors."""
import sys,hashlib,itertools
from pathlib import Path
import numpy as np
import r12_contract_ref as ref
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import stats12_gate as g

def test():
    if not __debug__:raise ValueError('assertions required')
    ref.test()
    idx=ref.paired_indices()
    assert np.array_equal(idx,g.indices())
    g.save_indices(ROOT/'tests/stats12_boot.npy')
    rng=np.random.default_rng(3012)
    u,z=rng.normal(size=(2,48,2,2,2))
    z[:,:,0,0]=u[:,:,0,1];z[:,:,1,1]=u[:,:,1,1]
    for d,actual,order in [(g.fair(u),ref.fair(u),['D00','D11','I','G12','G21','V_given_K']),
                           (g.channel(u,z),ref.channel(u,z),['K_given_V','phi_a','phi_m','phi_diff'])]:
        g.exact(np.column_stack([d[key]for key in order]),actual)
    x=rng.normal(size=(48,len(g.KEYS['FA'])));x[:,-1]=1.
    d=dict(zip(g.KEYS['FA'],x.T))
    a=g.family('FA',d)
    b=ref.family(x,idx)
    for i,col in enumerate(d):
        for k in ['lo','hi','mean','active']:g.exact(a['rows'][col][k],b[k][i])
        g.exact(a['rows'][col]['ordinary'],b['plain'][:,i])
    g.exact(a['q'],b['q'])
    d.pop('Q.I')
    missing=g.family('FA',d)
    assert not missing['complete']and missing['q']is None and all(r['lo']is None for r in missing['rows'].values())
    assert not g.family('FA',dict.fromkeys(g.KEYS['FA'],np.full(48,44.3165)))['rows']['G.I']['active']
    for packed in itertools.product([False,True],repeat=14):
        args=(packed[0],packed[1:3],packed[3:5],packed[5:7],packed[7],packed[8],packed[9:11],packed[11:13],packed[13])
        assert g.status(*args)==ref.status(*args)
    t=dict.fromkeys(g.CORE+['external_complete','external_verified'],True)
    families={name:g.family(name,{k:np.linspace(-1,1,48)+(10 if k.endswith('.D00')else 8 if k.endswith(('.G12','.I'))else 1)
                      for k in keys})for name,keys in g.KEYS.items()}
    extra={'internal_matrix':True}
    for p in g.POPS:
        for key in 'ALL_I ALL_G12 stress_I soft_I nkl_I normal_G12 nkl_G12 soft1_G12 A22_D00 A22_I_dev2 A22_I_dev1 A22_G12_dev1 A22_G12_dev2'.split():
            extra[p+'.'+key]=1.
    for m in 'BENM':extra['G.drop_I_'+m]=8.
    for p in g.FX:extra['FX.'+p+'.D00']=12.
    extra.update({'S.diff':3.,'S.dev1':1.,'S.dev2':5.,'S.B14':1.})
    for s in ['E','RF']:
        for split in ['dev1','dev2']:extra['D.shared.'+s+'.'+split]=1.
    run=lambda e=extra,y=t:g.decide(families,e,y)
    good=run()
    assert good['publication_potential']=='STRONG_CANDIDATE'and all(good['triggers'].values())
    assert run(y=dict(t,isolation=False))['verdict']=='INVALID_PENDING_REPAIR'
    assert run({**extra,'S.diff':2.999,'D.shared.E.dev2':0.})['triggers']=={'D':False,'S':False}
    for k in ('G.ALL_I','Q.ALL_G12','Q.stress_I'):
        assert run({**extra,k:0.})['verdict']=='HOLD_SCOPED'
    assert not run({**extra,'G.normal_G12':0.,'G.soft1_G12':0.,'G.nkl_G12':0.})['R']['G']
    assert not run({**extra,'G.drop_I_E':0.})['A']['G']
    fx=run(y=dict(t,external_verified=False))
    assert not fx['X_external']and fx['X_rtn']
    families['FX']=g.family('FX',{})
    r=run();assert not r['X_rtn']and r['publication_potential']=='SCOPED_CANDIDATE'
    for k in ('FA','FC1','FB','FC2'):
        before=families[k];families[k]=g.family(k,{})
        assert run()['verdict']=='INVALID_PENDING_REPAIR'
        families[k]=before
    print('PASS reference compatibility, 16,384 routes, active/constant/missing, trigger, external and boundary gates')
if __name__=='__main__':test()
