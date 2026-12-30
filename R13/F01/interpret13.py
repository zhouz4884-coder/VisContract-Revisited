"""Descriptive tables computed from existing locked arms. No new model or selection."""
from pathlib import Path
import numpy as np, pandas as pd, json
import stat13_core as core
BASE=Path(__file__).resolve().parent
def load(name):
    return pd.read_csv(BASE/'stats'/name,dtype={'arm':str},float_precision='round_trip')
def show(out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    p=load('results/paired.csv')
    p['family']=np.where(p.model=='Q','Q','G')
    x=p.groupby(['family','j','arm'])[['U','soft','KL','first','second','cut1','cut2']].mean().reset_index()
    x.groupby(['family','arm']).mean(numeric_only=True).drop(columns='j').to_csv(out/'means.csv')
    tr=load('tie_reversal.csv')
    tally=[]
    for side in ['canonical','L','H','both']:
        frame=p.copy()
        for row in tr.itertuples():
            if not (side==row.side or row.side=='both' and (row.arm,side)in [('LLH','H'),('HHL','L')]):continue
            sel=[row.arm]
            if row.arm in ['HHI','LLI']:sel+=['C'+row.arm[0]]
            ii=(frame.model==row.model)&(frame.j==row.j)&frame.arm.isin(sel)
            assert ii.sum()==len(sel)
            frame.loc[ii,'U']+=row.change
        columns={}
        for fam in ('G','Q'):
            tab=frame[frame.family==fam].groupby(['j','arm']).U.mean().unstack().sort_index()
            for label,a,b in [('g_L','LLH','LLL'),('g_H','HHH','HHL'),('LLH-CL','LLH','CL')]:
                columns[fam+'.'+label]=(tab[a]-tab[b]).to_numpy()
        res=core.family(columns)
        for name,row in res['rows'].items():
            tally.append(dict(side=side,key=name,**{k:row[k] for k in ['mean','lo','hi','wins','ties','losses','dev2','dev1']}))
    pd.DataFrame(tally).to_csv(out/'tie_intervals.csv',index=False)
    t=x.pivot(index=['family','j'],columns='arm',values='U')
    a,b=t.LLH-t.LLL,t.Q-t.LLL
    pd.DataFrame(dict(llh_minus_low=a,ordered_minus_low=b,ordered_minus_llh=b-a,
                      both_positive=(a>1e-10)&(b>1e-10))).to_csv(out/'paired_overlap.csv')
    kk=load('kl_and_forks.csv')
    assert kk.error.max()<=1e-9
    summary=[]
    for name in ['LLL__LLH','HHL__HHH','HLL__HHL','LLL__Q','LLL__S','LLL__21']:
        valid=kk[kk.pair==name].copy()
        assert len(valid)==480
        valid['family']=np.where(valid.model=='Q','Q','G')
        for tag,a in valid.groupby('family'):
            summary.append(dict(group=tag,pair=name,n=len(a),max_identity_error=a.error.max(),
                alignment=a.alignment.mean(),movement=a.movement.mean(),net=a.gain.mean(),
                n_nonpositive=int((a.alignment<=0).sum()),n_overshoot=int(((a.alignment>0)&(a.gain<=0)).sum()),
                n_improved=int((a.gain>0).sum()),turn1_forks=int(a[a.turn==1].changed.sum()),
                turn2_forks=int(a[a.turn==2].changed.sum()),turn2_inputs_different=int((~a[a.turn==2].same_input).sum())))
    pd.DataFrame(summary).to_csv(out/'kl_decomposition.csv',index=False)
    ray=json.loads((BASE/'stats/numerics.json').read_text(encoding='utf8'))['aggregates']
    select=[]
    for m,agg in ray.items():
        q=agg['Q.Qbounds'];r=agg['R.ray']
        select.append(dict(model=m,actual_q_heads=int(q[0]),near_zero_Q=int(q[1]),iter_not_converged=int(q[2]),Q_lower=q[3],Q_upper=q[4],S_error=q[5],
              r_points=int(r[0]),r_fallback=int(r[1]),r_target_energy=r[2],r_fallback_energy=r[3],r_outside_energy=r[4],r_mean=r[5]/r[0],
              r_sd=max(0,r[6]/r[0]-(r[5]/r[0])**2)**.5,r_less_half=int(r[7]),r_over_two=int(r[8])))
    pd.DataFrame(select).to_csv(out/'numerical_detail.csv',index=False)
if __name__=='__main__':show(BASE/'supplement')
