"""Independent CPU tests of R11 calibration-only DP and local ranking. No labels."""
import json,itertools,math,sys
from pathlib import Path
import numpy as np
import layout11 as L

def trials():
    if not __debug__:raise RuntimeError('Assertions required')
    kit=Path(__file__).resolve().parents[1]/'kit'
    assert L.digest((kit/'r11_reference.py').read_bytes())==next(row.split()[0]for row in (kit/'SHA256SUMS').read_text().splitlines()if row.split()[-1].endswith('r11_reference.py'))
    sys.path.insert(0,str(kit))
    import r11_reference as ref
    rng=np.random.default_rng(6122911)
    failures=0
    for test in range(80):
        w=list(map(int,rng.integers(1,4,3)));g=[test%3]if test%4 else []
        z=rng.integers(-4,5,(3,25))
        if not test%5:z*=0
        cap=int(rng.integers(sum(w)*2,10*sum(w)+3))
        available=[[(j,k,v)for j,(k,v)in enumerate(L.ACT)if i not in g or k==2]for i in range(3)]
        feasible=sorted((sum(z[i,j] for i,(j,_,_)in enumerate(seq)),[[k,v]for _,k,v in seq])
            for seq in itertools.product(*available)if sum(a*(k+v)for a,(_,k,v)in zip(w,seq))==cap)
        try:ans=L.solve(w,g,z,cap)
        except ValueError:
            failures+=1;assert not feasible
        else:
            assert feasible[0]==(ans['score'],ans['layout'])
            if len(feasible)>1:assert ans['runner']==feasible[1][1]and ans['gap']==feasible[1][0]-feasible[0][0]
            assert ref.objective_layout(w,g,z,cap)==ans['layout']
    hist=L.history();assert set(hist['units'])==set(L.UNITS)
    if (L.P.parent.parent/'R10'/'allow10.json').is_file():assert L.extract_history()==hist
    hist_counts={'A150':0,'A22':0}
    for unit in L.UNITS:
        tag,codec=unit.split('_');u=hist['units'][unit]
        curves=None if unit!='Q_rtn'else rng.random((12,28,25))
        plan=L.make(tag,codec,curves,hist)
        ref_layout=ref.make_panels(tag,u['width'],u['glob'],np.asarray(plan['mean_CF']))
        assert not any('U'in k for k in plan.keys())
        for panel in ('A150','A22'):
            q=plan['panels'][panel];names=q['K']+q['V']
            assert plan['layouts'][q['H']]==ref_layout[panel]['high']
            assert {plan['cert'][n]['sha']for n in names}=={r['sha']for r in ref_layout[panel]['plans']}
            if unit!='Q_rtn':
                hist_counts[panel]+=len(names)
                assert not any(plan['cert'][n]['R10'] or plan['cert'][n]['R9'] for n in names)
        def full(E):return dict(E=[E]*12,E_star=[.05]*12,mse=[1.]*12,mass=[E/3]*12,alpha=[E/2]*12,ber=[E]*12,in_kl=[1.]*12)
        r={'12':{'0':full(4),'C':full(1),'IP':full(1),'CONST12':full(1.25)},'21':{'0':full(2),'IP':full(2.5),'CONST12':full(2.2)}}
        for panel in ('A150','A22'):
            q=plan['panels'][panel]
            r[q['H']]={'0':full(.5)}
            for j,n in enumerate(q['K']):
                r[n]={'0':full(8),'C':full(1+j)}
        kl={a:{g:w['E']for g,w in row.items()}for a,row in r.items()}
        mixed={'12':{'00':[4]*12,'10':[2]*12,'01':[3.5]*12,'11':[1]*12},
               '21':{'00':[2]*12,'10':[2.5]*12,'01':[2]*12,'11':[2.5]*12}}if codec=='rot'else None
        z=L.predict(plan,r,[1.]*12,mixed)
        a=L.strong(plan,kl)
        assert ('prior'in z['pred']['A150'])==(tag!='Q')
        assert abs(z['uniform']['C']['I']-3)<1e-8
        if mixed:assert abs(z['uniform']['hybrid']['H']-2)<1e-8
        for p in ('A150','A22'):
            n=len(plan['groups']);a0=z['ranking'][p]['main']
            assert a0['R']['hi']==[0]and a0['P']['lo']==[0]
            assert len(a0['opposite'])==math.comb(n,2)
            assert a['opposite'][p]==z['opposite'][p]
            assert z['ranking'][p]['S']['P']['lo']==list(range(n))
            assert z['ranking'][p]['raw']['P']['flat']
            assert z['ranking'][p]['floor']['R']['flat']
            assert a0['same_fraction']['P_pairs_same']==1.
        json.dumps([z,a,plan],allow_nan=False)
    return dict(history=hist_counts,brute=80,infeasible=failures,synthetic=8,complete='CPU only')
if __name__=='__main__':print(json.dumps(trials(),ensure_ascii=False))

