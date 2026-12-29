"""No real locks, labels or outputs. Synthetic B3 orientation and bootstrap tests."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import numpy as np
from unittest.mock import patch
import dp10 as d
import dp10_score as s

def synthetic(tag,mode,flip):
    rules=['LS','IP'] if mode=='rot' else ['RTN','SHIFT']
    pairs=[];pred={};U={}
    vals=[-1,0,1]
    for j,t in enumerate(vals):
        a,b=[d.h([[1,1+j],[x,2]]) for x in (1,2)]
        pid=d.pair_id(a,b)
        pairs.append(dict(a=a,b=b,id=pid,old_a=[],old_b=[],old_pair=[],changed=[1]))
        row={}
        for metric in s.METRICS:
            left=t if metric=='alpha' else 0
            right=t if metric=='alpha' else 0
            row[metric]={rules[0]:dict(delta=2*left,choice=b if left>0 else a),
                         rules[1]:dict(delta=right,choice=b if right>0 else a), 'I':left}
        pred[pid]=row
        for side,g in enumerate(rules):
            U[a,g]=np.full(48,30.)
            U[b,g]=np.full(48,30.+(2-side)*3*t*flip)
    lock=dict(meta=dict(tag=tag,codec=mode,rate=1.25 if mode=='rot' else 1.5,cap=45,rules=rules),
              pairs=pairs,predictions=pred,local_sha='sample',protocol='synthetic')
    with patch.object(d,'load',lambda p:lock),patch.object(d,'_read',lambda p:b'abc'):
        original=s._allow
        with patch.object(s,'_allow',lambda:[dict(parent=k)for k in range(48)]):
            return s.collect(d.ROOT,U,'SYNTHETIC_ONLY')


def run():
    W=s._weights(48)
    assert W.shape==(s.DRAWS+49,48)
    assert np.allclose(W.sum(1),1) and (np.diag(W[1:49])==0).all()
    assert np.array_equal(s.signs([-1.e-10,1.e-10,1.1e-10]),[0,0,1])
    assert np.isclose(s.score(1,0),.5)
    assert np.isclose(s._midrank(np.array([1.,1.,3.]))@s._midrank(np.array([1.,2.,3.])),np.sqrt(.75))
    selections=[synthetic(k,'rot',-1 if k=='N' else 1) for k in s.CHECKPOINTS]
    a={k:[]for k in ('pairs','coverage')}
    q,levels=s._one(selections[0],'DEV',W,a)
    assert np.allclose(q['accuracy_interaction','alpha'],5/6)
    assert np.allclose(q['accuracy_interaction','mse'],.5)
    assert np.allclose(q['rank_interaction','alpha'],1.)
    assert np.isnan(q['rank_interaction','mse']).all()
    assert np.allclose(q['alpha_minus_U','mse'],1.)
    import io
    class FakePath:
        def __truediv__(self,k):return self
        def open(self,*args,**kwargs):return io.StringIO()
    mem={}
    with patch.object(d,'_read',lambda p:b'synth'),patch.object(d,'_safe_dir',lambda p,c:FakePath()),\
        patch.object(d,'_write',lambda p,x:None),patch.object(s,'_write_rows',lambda p,k,r:mem.update({k:r})),\
        patch.object(s,'_allow',lambda:[dict(parent=k)for k in range(48)]):
        allrows=s.aggregate(selections,'unused')
    def endpoint(tag,metric='mse',endpoint='alpha_minus_U'):
        return next(r for r in allrows if r['tag']==tag and r['group']=='DEV'
                    and r['metric']==metric and r['endpoint']==endpoint)
    assert np.isclose(endpoint('Gemma4models')['value'],.5)
    assert np.isclose(endpoint('N')['value'],-1.)
    assert np.isclose(endpoint('Gemma4models')['lo_adj'],.5)
    assert np.isclose(endpoint('Gemma4models','alpha','accuracy_interaction')['value'],2/3)
    assert len(mem['drop_model']) and len(mem['parents'])
    # A change in the held parent must flip a near-zero true direction.
    z=selections[0]
    z['pairrows'][2]['U'][0][1]=[0.]+[33.1]*47
    q,_=s._one(z,'DEV',W,a)
    assert np.isclose(q['accuracy_interaction','alpha'][0],.5)
    assert np.isclose(q['accuracy_interaction','alpha'][1],5/6)
    print('synthetic B3 directions, ties, 50000 parent draws, 4-model mean, rank and exclusions passed')

if __name__=='__main__':run()
