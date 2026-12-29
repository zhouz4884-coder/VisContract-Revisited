"""Purely synthetic test suite. Reads the two named CPU examples in ../kit, no labels and no model."""
from pathlib import Path
import sys,itertools,copy,json,time,hashlib
import numpy as np
import stat11 as s
KIT=Path(__file__).resolve().parent.parent/'kit'
for f in ('r11_scores.py','r11_reference.py'):
    assert (KIT/f).resolve()==KIT/f
sys.path.insert(0,str(KIT))
import r11_scores as ref,r11_reference as mathref


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-8,rtol=0)


def reject(f,*args):
    try:f(*args)
    except (ValueError,AssertionError,TypeError):return
    raise AssertionError(f'{f} unexpectedly accepted invalid input')


def spread(v):
    return np.full(48,v,dtype=np.float64)


def example():
    data={'parents':['synthetic_%02d'%i for i in range(48)],'units':{}}
    for name in s.UNITS:
        k=s.GROUP_COUNTS[name[0]]
        v={};pred={}
        for code,old,new in [('11',40,50),('12',50,75),('21',75,78),('22',80,88)]:
            v[code]={'0':spread(old),'ZERO':spread(old),'IP':spread(new),'CONST12':spread(new),
                    'C':spread(old+(15 if code.startswith('1')else 0)),'AVG1':spread(old+(10 if code.startswith('1')else 0)),
                    '-C':spread(old-(10 if code.startswith('1')else 0))}
            if name.endswith('rtn'):
                for key in ('IP','CONST12'):del v[code][key]
            if name.endswith('rot') and code in ('12','21'):
                for op in s.METH:
                    v[code].update({op+'00':spread(old),op+'11':spread(new),
                          op+'10':spread(73 if code=='12'else 78),op+'01':spread(55 if code=='12'else 75)})
        if name in s.G:
            v['J']={'0':spread(70),'IP':spread(88)}
            v['Jrot1']={'0':spread(66),'IP':spread(80)}
            v['Jrot2']={'0':spread(72),'IP':spread(81)}
        for tag in s.PANELS:
            v[tag+'_H']={'0':spread(90),'C':spread(90)}
            for i in range(k):
                r=30*(1-i/(k-1));p=20*i/(k-1);raw=90.-r-p
                v[tag+'_K'+str(i)]={'0':spread(raw),'C':spread(raw+r),'AVG1':spread(raw+2),
                           '-C':spread(raw-2),'ORACLE':spread(raw+5),'IP1':spread(raw+r*.9),'CONST1':spread(raw+r*.85)}
                if tag=='A22':v[tag+'_V'+str(i)]={'0':spread(81),'C':spread(81)}
            pred[tag]={'main':{'R':list(range(k-1,-1,-1)),'P':list(range(k))},
                       'k1':{'R':[1]*k,'P':[2]*k},
                       'raw':{'R':[0]*k,'P':list(range(k-1,-1,-1))},
                       'kl':{'R':list(range(k-1,-1,-1)),'P':list(range(k))}}
        data['units'][name]=dict(U=v,groups=list(range(k)),pred=pred,valid=True,controls=True,
                               closed={'12':'CLOSED_NATIVE','21':True},single=copy.deepcopy(v))
    return data


def simulated_decision():
    good={str(i):dict(technical_valid=True,robust=True,mean=14.,adjusted=[10.,20.])for i in range(1,13)}
    low={str(i):dict(technical_valid=True,robust=False,mean=-4.,adjusted=[-6.,-.1])for i in range(1,13)}
    signal=dict(gain12_ok=True,three_local=True,closed_BE=True,closer_residual=1.,closer_shift=1.,
                Q_H_positive95=True,controls={n:True for n in s.POOLS},
                vs_neg={n:1 for n in s.POOLS},reversed_in_two=True,chosen_X=1.,Qr_TR=1.,Qr_TP=1.,Gr_TR=1.,Gr_TP=1.)
    assert s.decision(good,signal)['verdict']=='GO_PREDICTIVE'
    v=dict(good);v['8']=low['8'];assert s.decision(v,signal)['verdict']=='GO_PREDICTIVE'
    assert not s.decision(v,signal)['routes']['same_intervention_crossed']
    assert s.decision(good,dict(signal,reversed_in_two=False))['verdict']=='GO_MECHANISM'
    assert s.decision(good,dict(signal,Gr_TR=-1))['verdict']=='GO_MECHANISM'
    assert s.decision(good,dict(signal,chosen_X=0.))['verdict']=='GO_MECHANISM'
    assert s.decision(good,dict(signal,closed_BE=None))['verdict']=='TECHNICAL_BLOCK'
    m=dict(good);m['5']=low['5']
    assert s.decision(m,signal)['verdict']=='GO_MECHANISM'
    assert s.decision(m,dict(signal,Q_H_positive95=None))['verdict']=='TECHNICAL_BLOCK'
    assert s.decision(m,dict(signal,Q_H_positive95=False))['verdict']=='HOLD_SCOPED'
    n=dict(m);n['4']=low['4'];n['9']=dict(low['9'],adjusted=[-3.,2.])
    assert s.decision(n,dict(signal,Q_H_positive95=None))['verdict']=='HOLD_SCOPED'
    assert s.decision(low,signal)['verdict']=='NO_GO_STANDALONE'
    n=dict(low);del n['2'];del n['3']
    assert s.decision(n,dict(signal,closed_BE=None,Q_H_positive95=None))['verdict']=='NO_GO_STANDALONE'
    n=dict(good);del n['9']
    assert s.decision(n,signal)['verdict']=='TECHNICAL_BLOCK'
    n['6']=low['6'];assert s.decision(n,signal)['verdict']=='GO_MECHANISM'
    n=dict(low);n['1']=dict(low['1'],adjusted=[-1,5]);n['4']=dict(low['4'],adjusted=[-1,5])
    assert s.decision(n,signal)['verdict']=='HOLD_SCOPED'
    n=dict(low);n['4']=good['4'];assert s.decision(n,signal)['verdict']=='HOLD_SCOPED'
    return 15


def probes(artifact=None):
    rng=np.random.default_rng(7482)
    checked=0
    for k in (3,4,7):
        for mode in ('random','ties','aligned','near','swap'):
            h=rng.uniform(0,100,size=48);a,b=rng.uniform(0,100,size=(2,k,48))
            r,p=rng.normal(size=(2,k))
            if mode=='ties':r=np.ones(k);p=np.zeros(k)
            if mode=='aligned':p=r.copy()
            if mode=='near':r[:2]=[0.,.8e-10];p[:2]=[0.,1.2e-10]
            if mode=='swap':p=-r
            u=s.cell(r,p,h,a,b);v=ref.cell(r,p,h,a,b)
            for key in ('R','T_R','T_P','reverse_R','reverse_P','chosen_minus_mean','n_reverse'):close(u[key],v[key])
            assert set(map(tuple,u['reverse_pairs']))==set(map(tuple,v['reverse_pairs']))
            if mode in ('ties','aligned'):assert u['n_reverse']==0
            if mode=='ties':close(u['T_R'],0.);close(u['T_P'],0.);close(u['chosen_minus_mean'],0.)
            checked+=1
    assert s._reverses(2.,-1.)and not s._reverses(3.,0.)and not s._reverses(1.9,-1.9)
    assert s._rho([1,2,3],[3,2,1])<-.99999 and s._rho([1,1,1],[1,2,3])is None
    reject(s.external,None,u,u,u)
    reject(mathref.objective_layout,[2],[0],np.zeros((1,25)),2)
    reject(s.cell,[1,2],[1,2],spread(0.),np.ones((2,47)),np.ones((2,48)))
    for a in [spread(0.),spread(-10.),np.r_[np.ones(24),np.zeros(24)],
              np.r_[np.ones(24),-np.ones(24)],np.r_[np.zeros(47),23.],rng.normal(7,4,size=48)]:
        x=s.summarize(a);y=ref.summarize(a)
        for k in y:close(x[k],y[k])
        if min(a[:24].mean(),a[24:].mean())<=0:assert not x['robust']
    assert s.signflip(np.r_[np.ones(4),np.zeros(44)])['p']==2./16
    assert s.signflip(np.r_[np.ones(18),np.zeros(30)])['p']==2./(2**18)
    assert s.signflip(spread(0.))['p']==1.
    assert not s.signflip(spread(10.))['exact']
    assert s.summarize(spread(10.),False)['stable_numeric']and not s.summarize(spread(10.),False)['robust']
    assert s._draws().shape==(50000,48)
    assert np.all(s._draws(48,True)[:,:24]<24) and np.all(s._draws(48,True)[:,24:]>=24)
    z=example()
    trial=copy.deepcopy(z);trial['parents'][-1]=trial['parents'][0];reject(s.run,trial)
    bad=copy.deepcopy(z)
    bad['units']['B_rot']['U']['12']['shift11'][1]=0.
    cells=s._read_units(bad)[1]
    assert not s._uniform(cells['B_rot'],'B_rot')['closed']
    bad=copy.deepcopy(z);bad['units']['B_rot']['closed']['12']='MATCHED_ONLY'
    rooms=s._read_units(bad)[1]
    assert not s._uniform(rooms['B_rot'],'B_rot')['closed']
    bad=copy.deepcopy(z);bad['units']['Q_rtn']['single']['A150_K0']['C']=spread(15.)
    assert ['Q_rtn','A150']in s.triggers(bad)['expand']
    bad=copy.deepcopy(z);bad['units']['N_rot']['single']['A22_K0']['C']=[None]*48
    assert s.triggers(bad)['missing']
    assert not s.triggers(z)['expand'] and not s.triggers(z)['missing']
    bad=copy.deepcopy(z);del bad['units']['Q_rot']
    p,c=s._read_units(bad)
    assert not s._primary({k:s._panel(v,k,'A150')for k,v in c.items()},'X','T_P',p)['available']
    u=s.run(z,dest=artifact,descriptive_ci=artifact is not None)
    assert u['verdict']=='GO_PREDICTIVE'
    close(u['primary']['1']['mean'],22.)
    close(u['primary']['2']['mean'],15.)
    close(u['primary']['9']['mean'],30.)
    close(u['primary']['10']['mean'],20.)
    return dict(synthetic=True,seed=s.SEED,cell_cases=checked,gate_tests=simulated_decision(),
                paired_draws=s.DRAWS,main_family=s.FAMILY,labels_used=False,
                checks=['all tie','all negative','endpoint failure','duplicate parent','infeasible DP',
                        'one-batch effect','ranking identity','missing external cell','denial with irrelevant failure',
                        'sign-flip exact and random','stratified parent draws','paired matrix','threshold sensitivity','expansion flags'],
                state='PASS')


if __name__=='__main__':
    start=time.monotonic();result=probes(sys.argv[1]if len(sys.argv)>1 else None)
    print(json.dumps(result,indent=1));print('synthetic only',round(time.monotonic()-start,2),'s')
