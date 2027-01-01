"""Synthetic mathematical and input-design checks, no neural models."""
import json,tempfile
import numpy as np
from pathlib import Path
from itertools import permutations
from r16_math import (double_center,cycle_margins,pair_coordinates,conditional_gap,
                      matched_arms,delta_value,live_delta,margin_prediction)
from r16_blocks import build

def score_test(root):
    from r16_score import assemble, evaluate, CORE, lines
    labels={t['id']:t for t in lines(root/'cal_truth.jsonl')}
    test_file=root/'test_simulation_only.jsonl'
    with test_file.open('w',encoding='utf8') as fh:
        for a in lines(root/'cal_inputs.jsonl'):
            k=a['id']
            y=labels[k]
            for mode in CORE:
                z=y['truth'][:]
                i,j=a['focus_questions']
                if mode=='Kswap' or (mode=='W0' and y['sign']<0) or (mode=='A' and y['sign']>0):
                    z[i],z[j]=z[j],z[i]
                item=dict(id=k,arm=mode,model='toy',modality='synthetic',run_id='test',
                     stopped=[True]*4,answers=z,status='ok',
                     scores=np.eye(4)[np.asarray(z,dtype=int)-5].tolist())
                fh.write(json.dumps(item)+'\n')
    group,rows=assemble(root,'cal',test_file)
    r=evaluate(rows,draws=1000)
    assert r['n_parents']==24
    assert all(r['estimates'][key]['mean']==1 for key in ['H1_W','H2_K','H3_G'])
    assert all(r['estimates'][key]['degenerate'] for key in ['H1_W','H2_K','H3_G'])
    return 'synthetic input passed, no model predictions'

def run():
    rng=np.random.default_rng(7708061)
    log={}
    def check(key,a,b,tol=2e-12):
        err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        log[key]=err
        if not (err<tol):raise ValueError(key+': '+str(err))
    n=10000
    l=rng.normal(size=(n,2,2))*5
    m=rng.uniform(.00001,1,size=(n,2))
    m[:5]=[[0,0],[0,.9],[.8,0],[1,1],[1e-18,.1]]
    l[:5]=[[[9,1],[10,2]],[[2000,1],[-2000,1]],[[3,8],[3,8]],[[11,0],[10,1]],[[1,2],[1,2]]]
    v=rng.normal(size=(n,2,7))
    r=matched_arms(l,m)
    w=r['w']; p=r['p']
    gap=lambda a:a[:,0,0]-a[:,1,0]
    for k in p:
        assert p[k].min()>=-1e-14 and p[k].max()<=1+1e-14
        check('mass_'+k,w[k].sum(-1),m)
    check('exposure_A_G',w['A'].sum(-2),w['G'].sum(-2))
    check('gap_N_A',gap(p['N']),gap(p['A']))
    check('gap_formula',gap(p['N']),conditional_gap(r['b'],r['d']))
    check('gap_G',gap(p['G']),np.tanh(r['d']/2))
    assert (np.abs(gap(p['N']))<=np.abs(gap(p['G']))+1e-14).all()
    delta=delta_value(r,v)
    check('opposite_outputs',delta[:,0],-delta[:,1])
    check('coefficient',delta[:,0],r['coeff'][:,None]*(v[:,0]-v[:,1]))
    for k in ['A','G','N']:
        step,_=live_delta(l,w['N'],v,k)
        check('live_'+k,step,delta_value(r,v,k,'N'))
    # First-order formula is exact for a linear suffix, both physical margins.
    g=rng.normal(size=(n,2,7))
    per_row=(delta*g).sum(-1)
    db,dd=margin_prediction(delta[:,0],g[:,0],g[:,1])
    check('gradient_b',db,per_row.mean(1))
    check('gradient_d',dd,(per_row[:,0]-per_row[:,1])/2)
    q=rng.normal(size=(500,4,8))
    k=rng.normal(size=(500,4,8))
    l=q@k.transpose(0,2,1)/np.sqrt(8)
    l2=(q+rng.normal(size=(500,1,8)))@k.transpose(0,2,1)/np.sqrt(8)
    m,gamma=cycle_margins(l)
    check('common_shift_cycle',gamma,cycle_margins(l2)[1])
    check('double_center_shift',double_center(l2-l),0)
    z=np.arange(4)
    byperm=np.array([(l[:,z,z]-l[:,z,pp]).sum(-1)/sum(z!=pp)
                     for pp in list(permutations(range(4)))[1:]])
    check('cycle_permutation_agreement',gamma,byperm.min(0))
    # Counterexample from the sixth review.
    e=np.eye(4)
    x=np.diag([10.,10.,1.,1.])
    y=x+11*np.outer(e[0]-e[2],e[1])
    assert cycle_margins(x)==(1.,1.) and cycle_margins(y)==(-1.,1.)
    assert np.linalg.norm(double_center(y-x))>1.
    # Each of the four physical orientations creates the correct sign.
    for truth in (1,-1):
        b,d=pair_coordinates(l[:,:2,:2])
        dif=l[:,:2,0]-l[:,:2,1]
        check(f'pair_margin_{truth}',truth*d-np.abs(b),
              np.minimum(truth*dif[:,0],-truth*dif[:,1]))
    with tempfile.TemporaryDirectory() as tmp:
        manifest=build(Path(tmp)/'synthetic')
        expected=json.loads(Path(__file__).with_name('expected_manifest.json').read_text())
        score_test_result=score_test(Path(tmp)/"synthetic")
        assert manifest==expected, 'generator/interpreter mismatch; record and inspect before use'
    return dict(evidence='CPU identities on random arrays and synthetic design only',
                score_test=score_test_result,pairs=n,cycle_panels=500,split_counts=manifest['split_counts'],
                maximum_abs_error=max(log.values()),errors=log)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not use python -O')
    print(json.dumps(run(),indent=2,allow_nan=False))
