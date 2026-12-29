"""Synthetic tests independent of all scoring data, using only the public planning interface."""
from pathlib import Path
import hashlib,json,math,copy
import numpy as np
import second11 as s

def constant(v):
    return [float(v)]*48

def build(strong=True):
    data=dict(parents=list(range(48)),units={});locked={}
    for name in s.CELLS:
        n=s.LENS[name[0]]
        u=dict(U={},valid=True,controls=True,closed={'12':True,'21':True})
        if name in s.G or name in s.QR:
            for arm in ('12','21'):
                x,y,z,t=(20,68,66,25)if arm=='12'else(70,72,70,71)
                if not strong:x=y=z=t=50
                a={'0':constant(x),'IP':constant(y),'ZERO':constant(x),'C':constant(x)}
                for path in ['residual','shift']:
                    for label,val in [('00',x),('11',y),('01',t),('10',z)]:
                        a[path+label]=constant(val)
                u['U'][arm]=a
        locked[name]=dict(pred={})
        for p in ('A150','A22'):
            pred=dict(R=[20,3]+[2]*(n-2),P=[0,10]+[4]*(n-2))
            locked[name]['pred'][p]=dict(main=pred)
            u['U'][p+'_H']={'0':constant(90),'C':constant(90)}
            for i in range(n):
                after=90-pred['P'][i]if strong else 90
                raw=after-pred['R'][i]if strong else after
                a={'0':constant(raw),'C':constant(after),'-C':constant(raw),'AVG1':constant(raw),'ORACLE':constant(after)}
                u['U'][p+'_K'+str(i)]=a
                if p=='A22':u['U'][p+'_V'+str(i)]={'0':constant(70),'C':constant(70)}
        data['units'][name]=u
    return data,locked

def test():
    t=[]
    def check(a,b,verdict):
        u=s.frame(a,b,full=False)
        assert u['verdict']==verdict,u['verdict']
        t.append(verdict)
        return u
    a,b=build()
    original=check(a,b,'GO_PREDICTIVE')
    assert original['primary']['1']['mean']==46 and original['primary']['2']['mean']==42
    assert all(abs(original['primary'][str(k)]['mean']-z)<1.e-11 for k,z in [(9,18),(10,10)])
    # Overriding a complete single-panel must never leak the batch.
    a,b=build();z=a['units']['Q_rot'];z['single']=copy.deepcopy(z['U']);z['override']={'A150':True}
    z['U']['A150_K0']['C']=constant(0)
    cc=check(a,b,'GO_PREDICTIVE');assert cc['primary']==original['primary']
    del z['single']['A150_K0']['C']
    check(a,b,'TECHNICAL_BLOCK')
    a,b=build();del a['units']['Q_rtn'];out=check(a,b,'TECHNICAL_BLOCK');assert not out['primary']['12']['available']
    a,b=build();a['units']['B_rot']['closed']['12']=False
    check(a,b,'TECHNICAL_BLOCK')
    a,b=build();a['parents'][-1]=a['parents'][0]
    try:s.frame(a,b,False)
    except ValueError:t.append('duplicate rejected')
    else:raise AssertionError('duplicate accepted')
    a,b=build()
    for z in b.values():z['pred']['A150']['main']['P']=z['pred']['A150']['main']['R']
    o=check(a,b,'GO_MECHANISM');assert not o['flags']['P']and o['primary']['11']['mean']==o['primary']['12']['mean']==0
    a,b=build()
    for z in b.values():
        x=z['pred']['A150']['main']
        x['R']=[1.]*len(x['R']);x['P']=[2.]*len(x['P'])
    o=check(a,b,'GO_MECHANISM');assert o['primary']['9']['mean']==o['primary']['10']['mean']==0
    a,b=build();b['Q_rot']['pred']['A150']['main']['R']=[1.]*7
    o=check(a,b,'GO_MECHANISM')
    assert abs(o['primary']['9']['mean']-12.)<1.e-10 and o['counts']['Q_rot']['A150']['n_reverse']==0
    a,b=build();b['B_rtn']['pred']['A150']['main']['R']=[1.]*3
    o=check(a,b,'GO_PREDICTIVE');assert abs(o['primary']['9']['mean']-15.)<1.e-10
    a,b=build(False);check(a,b,'NO_GO_STANDALONE')
    a,b=build(False);a['units']['E_rot']['closed']['12']=False
    check(a,b,'HOLD_SCOPED')
    a,b=build()
    for item in a['units'].values():
        if '12'in item['U']:
            for path in ('residual','shift'):
                item['U']['12'][path+'10']=constant(1)
                item['U']['21'][path+'10']=constant(99)
    check(a,b,'HOLD_SCOPED')
    del a['units']['Q_rtn']
    check(a,b,'HOLD_SCOPED')
    for x in [np.zeros(48),np.r_[1.,np.zeros(47)],np.r_[np.zeros(24),np.ones(24)],np.r_[np.ones(24),-np.ones(24)],-np.arange(48.)]:
        z=s.describe(x,True)
        assert not z['robust']
        t.append('fragile or negative')
    a,b=build()
    for tag in s.G:
        a['units'][tag]['U']['12']['IP'][:24]=constant(1)[:24]
    p=s.frame(a,b,False)
    assert not p['primary']['1']['robust']
    # Independent bootstrap from direct repeated row indexing, not multinomial counts.
    x=np.random.default_rng(17).normal(size=48)
    seed=6122911
    a1=np.random.default_rng(seed).integers(0,48,size=(50000,48));a2=np.random.default_rng(seed).integers(0,24,size=(50000,48));a2[:,24:]+=24
    q1,q2,q3,q4=s.ranges(x)
    for a0,r in [(a1,q1+q2),(a2,q3+q4)]:
        np.testing.assert_allclose(r,np.quantile(x[a0].mean(1),[.025,.975,.025/12,1-.025/12]),atol=1.e-12,rtol=0.)
    t.append('paired and stratified draws')
    assert s.signed_sensitivity(np.ones(8))['p']==2/256
    t.append('exact signs')
    d,_=build();r=s.run(d)
    assert len(r['primary'])==12 and s.comparison(r,r)['ok']
    bad=copy.deepcopy(r);bad['primary']['12']['mean']+=2e-8
    assert not s.comparison(r,bad)['ok']
    json.dumps(r,allow_nan=False)
    t+=['frozen ordinal predictions on synthetic U','sensitivity to change']
    return dict(scope='CPU synthetic only',sha=hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest(),tests=t)
if __name__=='__main__':print(json.dumps(test()))

