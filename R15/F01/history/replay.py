"""R15 retrospective audit of published R12 and R14 numbers only. No models or raw data."""
from pathlib import Path
from zipfile import ZipFile
from itertools import combinations
import hashlib, json, math, sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT / 'R12' / 'F01'
if (A/'R12_F01_share'/'results').exists():
    A = A / 'R12_F01_share'
A = A / 'results'
B = ROOT / 'R14' / 'Pilot01'
FILES = {
    'p0/anonymous.csv.gz': 'a040eb343cefc3b3db9b84df41887df0f1d32e8c86a93bd83f90ea420cec5620',
    'p0/turns.csv.gz': '5a967269e1697e67a52f68c093812cdff6db6eb70878df610816164565a2a934',
    'cal_summary/grid.csv.gz': 'dc3fc1550cffbc2100b418094046ce54a9afe0d4564d2cfb0a064d2280a8c099',
    'geometry/geo12_uniform.csv': 'bf12f37c4b9c54c1a9ec8ba076647f9d81408a8832477ac2a6f70a0952913413',
    'geometry/geo12_groups.csv': 'cd8b5502a74b33477a7d2e0ec8285c32d2ba8099a5e355718426fa28385ce9d7',
    'observations.zip': 'f131568ef986b5b7b5fca47ab95e42552e7e89762b64becf2bf38003e355ebb0'
}
SEED = 150115
DRAWS = 50_000
def require(ok, message):
    if not ok:
        raise ValueError(message)
def path(name):
    p=(B if name=='observations.zip' else A)/name
    require(hashlib.sha256(p.read_bytes()).hexdigest()==FILES[name], 'source changed '+name)
    return p
def frame(name):
    return pd.read_csv(path(name), dtype={'layout':str,'mask':str}, float_precision='round_trip')
def observations():
    rows=[]
    coeff=[]
    xi_bins=[]
    with ZipFile(path('observations.zip')) as z:
        def get(n):return json.loads(z.read('public/'+n))
        for m,n in [('B',35),('Q',28)]:
            folds=[get(f'fitA/{m}/params_{j}.json') for j in range(12)]
            owners=[]
            for i in range(n):
                group=get(f'evalA/{m}/sites{i:02d}.json')['rows']
                require(len(group)==12,'fold count')
                for j,r in enumerate(group):
                    require(r['j']==j and r['model']==m and r['layer']==i,'paired site')
                    u=folds[j]['params'][i]
                    require(u['train']==[k for k in range(12) if k!=j] and folds[j]['fold']==j,'parent leakage')
                    betas=np.array(u['beta'])
                    s=r['scale']
                    require(s>0 and abs(s-u['scale'])<1e-10*max(1,s),'scale')
                    c,d=r['C']/s,r['D']/s
                    site={'model':m,'layer':i,'owner':r['physical'],'j':j,'scale':s,
                          'n_beta':len(betas),'beta_sum':float(betas.sum()),'beta_gt1':int((betas>1).sum()),
                          'curvature_coeff':d,'K_linear_coeff':c}
                    for name,metric in [('K','L'),('J','RV'),('A','RAV')]:
                        y=np.array([r[metric][a] for a in ['raw','half','full']])
                        site[name+'0'],site[name+'05'],site[name+'1']=y
                        site[name+'_choice']=int(y.argmin())/2
                        site[name+'_linear_coeff']=d+y[0]-y[2]
                        require(abs(2*(y[0]+y[2]-2*y[1])-d)<1e-10,'non-quadratic recorded distances')
                    site['xi']=site['J0']-site['J1']-site['K0']+site['K1']
                    site['xi_check']=2*(site['J0']-site['J05']-site['K0']+site['K05'])
                    site['xi_C']=site['J_linear_coeff']-c
                    site['choice_change']=site['J_choice']-site['K_choice']
                    require(abs(site['xi']-site['xi_check'])<1e-10 and abs(site['xi']-site['xi_C'])<1e-10,'Xi disagreement')
                    rows.append(site)
            f=pd.DataFrame(r for r in rows if r['model']==m)
            require(f.groupby('layer').owner.nunique().eq(1).all(),'one archive owner per read layer')
            if m=='B':
                require(f.query('layer in [14,19,24,29,34]').owner.eq(14).all(),'shared owner binding')
            bins=([('0,1',[0,1]),('2-27',range(2,n))] if m=='Q' else
                  [('4,9,14',[4,9,14]),('14',[14]),('19,24,29,34',[19,24,29,34]),
                   ('local',[i for i in range(n) if i%5!=4])])
            for name,ids in bins:
                sub=f.loc[f.layer.isin(ids)]
                xi_bins.append(dict(model=m,layers=name,n=len(sub),positive=int((sub.xi>0).sum()),negative=int((sub.xi<0).sum()),
                      larger=int((sub.choice_change>0).sum()),smaller=int((sub.choice_change<0).sum()),
                      unchanged=int((sub.choice_change==0).sum()),mean_beta=sub.beta_sum.sum()/sub.n_beta.sum(),
                      gt1_fraction=sub.beta_gt1.sum()/sub.n_beta.sum(),mean_xi=float(sub.xi.mean()),
                      min_abs_xi=float(sub.xi.abs().min()),full_to_raw=int(((sub.K_choice==1)&(sub.J_choice==0)).sum())))
            for key in ['K','J','A']:
                # Each fold uses its own fitted temperature. This is a single t shared across rows.
                d=f.curvature_coeff.mean()
                b=f[key+'_linear_coeff'].mean()
                optimum=b/(2*d)
                pair=2*optimum-1
                if (m,key) not in [('Q','K'),('B','J')]: continue
                require(0<pair<1,'matching t not feasible')
                for e in ['K','J','A']:
                    pred=f[e+'0']-pair*f[e+'_linear_coeff']+pair**2*f.curvature_coeff
                    grouped=(pred-f[e+'1']).groupby(f.j).mean()
                    if e==key:require(abs(grouped.mean())<1e-10,'symmetric quadratic mismatch')
                    coeff.append(dict(model=m,matched=key,measured=e,t_star=optimum,t_minus=pair,loss_minus=pred.mean(),
                                      loss_full=f[e+'1'].mean(),fractional_drop=1-f[e+'1'].mean()/pred.mean(),
                                      full_wins=int((grouped>1e-10).sum()),t_minus_wins=int((grouped<-1e-10).sum())))
    return pd.DataFrame(rows),pd.DataFrame(xi_bins),pd.DataFrame(coeff)

def geometry():
    cols=['cell','layout','mask','subset','KL_in','entropy_bf','entropy','E_proj_joint']
    un=frame('geometry/geo12_uniform.csv')
    gr=frame('geometry/geo12_groups.csv')
    def subset(t):
        f=t[(t['layout']=='12') & (t['mask'].isin(['C1_GL','11'])) & t.cell.str.endswith('_rot')].copy()
        f['rule']=f['mask'].map({'C1_GL':'GL','11':'GG'})
        f['slope']=f['KL_in']+f['entropy_bf']-f['entropy']
        return f
    u=subset(un)[cols+['rule','slope']]
    g=subset(gr[(gr.scope=='GLOBAL')&(gr.panel=='uniform')])[cols+['group','owners','readers','rule','slope']]
    u0=u.set_index(['cell','rule','subset'])['slope'].sort_index()
    g0=g.groupby(['cell','rule','subset']).slope.mean().sort_index()
    require(u0.index.equals(g0.index) and np.max(abs(u0-g0))<1e-10, 'group weighting mismatch')
    return u,g

def load_scores():
    raw=frame('p0/anonymous.csv.gz')
    t=frame('p0/turns.csv.gz')
    c=raw[(raw.scope=='GLOBAL')&(raw.panel=='C1')&raw.impl.isin(['res','shift'])&(raw.layout=='12')&(raw.decoder=='FIT')&(raw.cell.str.endswith('_rot'))]
    keys=['execution_id','j','cell','impl','donor','anonymous_parent']
    df=c.merge(t[keys+['first_diff1','first_gap1','ref1','arm1','same1']],on=keys,validate='one_to_one')
    require(len(df)==len(c)==1920,'C1 coverage')
    require(c.groupby(['cell','j']).file_sha.nunique().eq(1).all(),'different archives')
    # Control records only. This is not the same intervention as C1.
    c2=raw[(raw.panel=='C2')&(raw.cell=='E_rot')&(raw['group']=='3')&(raw.j.isin([13,19,23,29,39,47]))&
           (raw.scope=='GLOBAL')&(raw.layout=='12')&(raw.decoder=='CONST1')&(raw.donor.isin(['GL','GG']))]
    require(len(c2)==24 and (c2['first']==0).all(),'C2 check')
    bf=raw[(raw.panel=='A')&(raw.scope=='GLOBAL')&(raw.decoder=='BF')&(raw.cell.str.endswith('_rot'))]
    return df,bf

def paired(df,bf,model,impl='res'):
    q=df[(df.cell==model+'_rot')&(df.impl==impl)]
    arms=[q[q.donor==k].set_index('j').sort_index() for k in ('GL','GG')]
    ref=bf[bf.cell==model+'_rot'].set_index('j').sort_index()
    for z in arms:
        require(z.index.tolist()==list(range(48)) and z.anonymous_parent.equals(ref.anonymous_parent),'task binding')
        require(z.split.tolist()==['DEV2']*24+['DEV1']*24,'batch binding')
    return arms[0],arms[1],ref
def divergence(x,y):
    return x*math.log(x/y)+(1.-x)*math.log((1.-x)/(1.-y))
def gap_bound(gl,gg,N):
    def sig(a):return 1./(1.+math.exp(-a))
    X=sig(gl.ref1);L=sig(-gl.first_gap1);a=1/(1+(N-1)*math.exp(-gg.first_gap1));b=sig(gg.first_gap1)
    require(gl.first_diff1==0 and gg.first_diff1==-1 and X>L,'invalid margin bound')
    upper=max(-math.log(1.-b), max(divergence(X,a),divergence(X,b))-divergence(X,L))
    return dict(teacher_top_max=X,gl_teacher_top_max=L,gg_teacher_top_min=a,gg_teacher_top_max=b,
                teacher_margin_improvement_min=gl.first_gap1+gg.first_gap1,
                selected_bernoulli_increase_max=upper,other_conditional_term_increase_min=gg.KL_1-gl.KL_1-upper,
                nearest_tie_KL_max=divergence(X,.5))

def six_cases(df,bf):
    grid=frame('cal_summary/grid.csv.gz')
    vals=grid.loc[(grid.cell=='E_rot')&(grid.layout=='12')&(grid.scope=='GLOBAL'),'vocab']
    require(vals.nunique()==1 and vals.iloc[0]==262144,'CAL vocabulary')
    result={};data=[]
    for impl in ['res','shift']:
        gl,gg,ref=paired(df,bf,'E',impl)
        KL=gg.KL_1-gl.KL_1;du=gg.U-gl.U;dr=gg['first']-gl['first']
        chosen=(KL>1e-8)&(dr>1e-8)
        good=ref['first'].eq(100)
        require(chosen[chosen].index.tolist()==[13,19,23,29,39,47],'six examples')
        for j in chosen[chosen].index:
            data.append(dict(impl=impl,j=int(j),BF=ref.loc[j,'first'],GL=gl.loc[j,'first'],GG=gg.loc[j,'first'],
                      KL_GL=gl.loc[j,'KL_1'],KL_GG=gg.loc[j,'KL_1'],U_GL=gl.loc[j,'U'],U_GG=gg.loc[j,'U'],
                      divergence_GL=int(gl.loc[j,'first_diff1']),divergence_GG=int(gg.loc[j,'first_diff1'])))
        result[impl]=dict(U_GL=gl.U.mean(),U_GG=gg.U.mean(),first_GL=gl['first'].mean(),first_GG=gg['first'].mean(),
           wins=int((dr>1e-8).sum()),losses=int((dr<-1e-8).sum()),first_gain_share=dr[chosen].sum()/dr.sum(),
           both_gain_share=du[chosen].sum()/du.sum(),KL1_delta_sum=KL.sum(),KL1_delta_six=KL[chosen].sum(),
           KL1_delta_other_mean=KL[~chosen].mean(),KL1_GL=gl.KL_1.mean(),KL1_GG=gg.KL_1.mean(),
           KL1_median_GL=gl.KL_1.median(),KL1_median_GG=gg.KL_1.median(),KL1_lower=int((KL<0).sum()),
           KLOld_GL=gl.KL.mean(),KLOld_GG=gg.KL.mean(),BF_perfect_n=int(good.sum()),
           BF_perfect_KL1_delta=KL[good].mean(),BF_perfect_exact_GL=int(gl.first_diff1[good].eq(-1).sum()),
           BF_perfect_exact_GG=int(gg.first_diff1[good].eq(-1).sum()),
           conditional_bounds={str(j):gap_bound(gl.loc[j],gg.loc[j],int(vals.iloc[0]))for j in (13,39)})
    return result,pd.DataFrame(data)

def exact_selection(payoff,score,subsets):
    # All (24 choose 6)^2 pairs, no enumeration of their Cartesian product.
    s_left=score[subsets].sum(1);s_right=score[subsets+24].sum(1)
    v_left=payoff[subsets].sum(1);v_right=payoff[subsets+24].sum(1)
    order=np.argsort(s_right);s_right=s_right[order];v_right=v_right[order]
    n=len(order)
    cum=np.r_[0.,np.cumsum(v_right)]
    results=[]
    for key,side in ((1e-12,'right'),(-1e-12,'left')):
        # g = KL_GG - KL_GL. Strict GL win when g>0. Ties counted half.
        cut=np.searchsorted(s_right,key-s_left,side=side)
        count=n-cut
        total=((payoff.sum()-v_left)*count-(cum[-1]-cum[cut])).sum()
        results.append((count.sum()/(n*n),total/(n*n*36)))
    return dict(exact_GL_prob=results[0][0],exact_tie_prob=results[1][0]-results[0][0],
                exact_gap=(results[1][1]+results[0][1])/2)
def reselect(df,bf):
    rng=np.random.default_rng(SEED)
    masks=np.argpartition(rng.random((DRAWS,2,24)),kth=5,axis=2)[:,:,:6]
    take=np.hstack((masks[:,0],24+masks[:,1]))
    all6=np.array(list(combinations(range(24),6)),dtype=np.int32)
    out=[]
    for tag in ['E','Q','B','M','N']:
        gl,gg,ref=paired(df,bf,tag)
        payoff=(gg.U-gl.U).to_numpy()
        gains=(payoff.sum()-payoff[take].sum(1))/36
        a=gl.KL_1.to_numpy();b=gg.KL_1.to_numpy()
        scores={'mean_first_KL':b-a,'mean_both_KL':(gg.KL-gl.KL).to_numpy(),
          'trajectory_mismatch':gg.first_diff1.ge(0).to_numpy().astype(float)-gl.first_diff1.ge(0).to_numpy().astype(float),
          'first_top1_mismatch':gg.first_diff1.eq(0).to_numpy().astype(float)-gl.first_diff1.eq(0).to_numpy().astype(float)}
        roll={k:s[take].mean(1)for k,s in scores.items()}
        roll['median_by_arm']=np.median(b[take],axis=1)-np.median(a[take],axis=1)
        roll['median_paired_difference']=np.median((b-a)[take],axis=1)
        for k,r in roll.items():
            pos=(r>1e-12)
            tie=(np.abs(r)<=1e-12)
            loss=(pos+.5*tie)*gains
            row=dict(model=tag,rule=k,GL_prob=pos.mean(),tie_prob=tie.mean(),
                    GG_minus_chosen_U=loss.mean(),MCSE_GL=pos.std(ddof=1)/np.sqrt(DRAWS),
                    MCSE_gap=loss.std(ddof=1)/np.sqrt(DRAWS))
            if k in scores:
                row.update(exact_selection(payoff,scores[k],all6))
                require(abs(row['exact_gap']-row['GG_minus_chosen_U'])<.3,'MC vs exact')
            out.append(row)
    return pd.DataFrame(out)
def main():
    require(__debug__,'run Python without -O')
    sites,bins,match=observations()
    uniform,groups=geometry()
    df,bf=load_scores()
    result,six=six_cases(df,bf)
    simulated=reselect(df,bf)
    report=dict(source_sha=FILES,draws=DRAWS,seed=SEED,all_partitions=math.comb(24,6)**2,
       historical_replay_only=True,
       Xi_error_half=float(np.max(abs(sites.xi-sites.xi_check))),Xi_error_linear=float(np.max(abs(sites.xi-sites.xi_C))),
       E4B=result)
    outputs={'sites.csv':sites,'directions.csv':bins,'equal_error.csv':match,'slope_uniform.csv':uniform,
          'slope_groups.csv':groups,'six.csv':six,'selection.csv':simulated}
    if '--write' in sys.argv:
        for fn,f in outputs.items():
            p=HERE/fn
            if not p.exists():f.to_csv(p,index=False,lineterminator='\n')
        p=HERE/'audit.json'
        if not p.exists():p.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for fn,f in outputs.items():
        actual=pd.read_csv(HERE/fn,dtype={'layout':str,'mask':str,'owners':str,'readers':str},float_precision='round_trip')
        expected=f.reset_index(drop=True).copy()
        for key in ('readers','owners'):
            if key in expected:expected[key]=expected[key].astype(str)
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,atol=1e-11,rtol=1e-11)
    def same(a,b):
        if isinstance(a,dict):
            require(a.keys()==b.keys(),'field drift')
            for k in a:same(a[k],b[k])
        elif isinstance(a,float):require(math.isclose(a,b,abs_tol=1e-11,rel_tol=1e-11),'number drift')
        else:require(a==b,'value drift')
    same(report,json.loads((HERE/'audit.json').read_bytes()))
    print('PASS: historical R12 and R14 replay only, 756 sites, 48 paired documents, six scores, controls and 50k splits.')
if __name__=='__main__':main()
