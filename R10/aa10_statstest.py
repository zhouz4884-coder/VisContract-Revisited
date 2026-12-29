"""CPU-only arithmetic tests for A2/A3 statistics. All scores are generated here, no files read."""
import numpy as np
import json
import aa10_stats as st
import aa10_endpoint as ep


def run():
    rng=np.random.default_rng(822)
    tags='BENM';raw=[];panels={}
    for m in tags:
        panel={}
        for rate in st.RATES:
            ok=rate=='1.25'or m in 'BM'
            if ok:
                status={k:dict(status='CLOSED_NATIVE',nshift={'status':'CLOSED_NATIVE','strict_combined':'CLOSED_NATIVE'})for k in ('J','F')}
                panel['results/'+rate+'/a']={'graded':{'layouts':status,'direction_agrees':True}}
            for j in range(48):
                def vals():
                    return dict(U=float(rng.integers(100)),first=5.,own=6.,both=0.,KL=.5,KL_first=.4,KL_fixed=.6,first_cut=False,own_cut=False)
                native=[k+'_'+z for k in ('J','F')for z in ('LS','IP')]
                ext=[k+'_'+z for k in ('J','F')for z in ('NORM','CONST12','IP12','L6')]
                if rate=='1.25':
                    ext+=[k+'_'+z for k in ('J','F')for z in ('R','OTHER')]
                    if m in 'BM':ext+=[k+'_'+z for k in ('addK','rest')for z in ('LS','IP')]
                scores={'batch17':{k:vals()for k in native+ext},'solo':{k:vals()for k in native}}
                if ok:
                    for k in ('native8','native12','direct'):scores[k]=scores['solo']
                    for k in ('split','shift','nshift'):scores[k]={l+'_'+s:vals()for l in 'JF'for s in st.CELLS}
                rulemap={'NORM':'NORM','IP12':'IP12','CONST12':'CONST12','lambda':'L6'}
                eff=st.effects(scores,rulemap)
                fees={k:{s:100 for s in (('J','F','addK','rest')if m in 'BM'and rate=='1.25'else('J','F'))}for k in ('LS','IP')}
                raw.append(dict(tag=m,slot=j,index=47-j,rate=rate,sha=str(j),parent=str(j),
                           lambda_rule='L6',buyer={},fees=fees,arms=scores,effects=eff,
                           forks={'solo_vs_batch17':{z:dict(first=None,own=None)for z in native}},
                           files={k:dict(batch=0,second_width=100)for k in scores['batch17']}))
        panels[m]=dict(groups=panel)
    s=st.analyze(raw,panels,tags)
    vals=np.array([np.mean([x['effects']['U']['solo']['I']for x in raw if x['slot']==i and x['rate']=='1.25'])for i in range(48)])
    z=np.random.default_rng(6122811).integers(48,size=(50000,48))
    target=np.quantile(vals[z].mean(1),[.025,.975,.025/4,1-.025/4])
    result=s['decision']['I']
    np.testing.assert_allclose([result[k]for k in ('lo','hi','family_lo','family_hi')],target,atol=1.e-12)
    assert s['decision']['H_native_identified']
    assert 'split'not in s['stats']['1.5']['DEV']['ALL']['by_metric']['U']
    assert 'split'in s['stats']['1.5']['DEV']['BM']['by_metric']['U']
    assert st.markdown(s) and json.dumps(s,ensure_ascii=False,allow_nan=False)
    print('Synthetic 4x48x2 formula, group membership, cost partitions, 50k CI and JSON serialization passed.')


if __name__=='__main__':run()
