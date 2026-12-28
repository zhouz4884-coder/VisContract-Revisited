"""Conditional min/max order-statistics control, independent of the model and pages.
For one K channel in one group assume exact min and max, unique extremizers,
exchangeable positions, and iid residual draws conditional on the endpoint labels.
"""
from pathlib import Path
import json
import numpy as np
from check_second import sm,kl,corr,odds2

SEED=19312
ROOT=Path(__file__).resolve().parent

def moments(count,mu=.25,m2=1/12):
    tau=1-1/count
    return tau*mu,tau*m2-tau**2*mu**2,-(mu/count)**2

def endpoint(c):
    tau=np.ones(c.shape,dtype=np.float64)
    for j in (0,3):
        mask=(c==j);n=mask.sum(axis=1,keepdims=True)
        tau=np.where(mask,1-1/np.maximum(1,n),tau)
    return tau

def calibrate(x,c,a,s,aware):
    g=endpoint(c) if aware else np.ones(c.shape)
    d=x-(a+s*c)
    u=np.zeros(4);m2=np.zeros(4)
    for k in range(4):
        mask=c==k
        den=np.sum(np.square(g*s)*mask)
        if den<1e-20:continue
        u[k]=np.sum((g*s*d)*mask)/den
        m2[k]=max(u[k]**2,np.sum(g*d*d*mask)/den)
    return u,m2

def minmax(x,round_meta):
    a=x.min(1,keepdims=True)
    s=(x.max(1,keepdims=True)-a)/3
    c=np.rint((x-a)/np.maximum(1.e-15,s)).clip(0,3).astype(int)
    if round_meta:
        # original keys are coded with unrounded parameters
        a=a.astype('f2').astype('f8');s=s.astype('f2').astype('f8')
    return x,c,a,s

def exact_ctrl():
    # One group, one coordinate; check count statistics directly by simulation.
    rng=np.random.default_rng(SEED); N=65536; rows=[]
    for n in (1,2,3,8,32):
        r=rng.uniform(0,.5,size=(N,n))
        r[np.arange(N),rng.integers(0,n,N)]=0.
        mean,var,cov=moments(n)
        cm=np.mean(r)
        cv=np.mean((r-mean)**2)
        pair=np.mean(((r-mean).sum(1)**2-((r-mean)**2).sum(1))/(n*max(1,n-1)))
        assert abs(cm-mean)<.002 and abs(cv-var)<.001
        if n>=2:assert abs(pair-cov)<.0005
        rows.append(dict(n=n,mean=mean,sample_mean=cm,variance=var,sample_variance=cv,
                         covariance=cov if n>=2 else None,sample_covariance=pair if n>=2 else None))
    return rows

def trial_codes():
    rng=np.random.default_rng(SEED+1)
    # The score scale per coordinate is absorbed into alpha, text scores are fixed.
    cases=[]
    for counts in ((1,3,2,2),(2,1,1,4),(4,1,1,2)):
        codes=np.repeat(np.arange(4),counts)
        for law in ('exchangeable','known_first'):
            draws=65536;R=rng.uniform(-.5,.5,(draws,len(codes)))
            mu=np.zeros(len(codes));Sigma=np.diag(np.ones(len(codes))/12)
            for code,sg in ((0,1),(3,-1)):
                ix=np.flatnonzero(codes==code); n=len(ix)
                m,v,c=moments(n)
                mu[ix]=m*sg
                Sigma[np.ix_(ix,ix)]=c
                Sigma[ix,ix]=v
                R[:,ix]=sg*rng.uniform(0,.5,(draws,n))
                idx=rng.choice(ix,draws) if law=='exchangeable' else np.full(draws,ix[0])
                R[np.arange(draws),idx]=0.
            for alpha in (.5,2.):
                xhat=np.r_[alpha*(codes-1.5),[.7,-.7]]
                st=np.pad(Sigma*alpha**2,((0,2),(0,2)))
                center=xhat+alpha*np.r_[mu,[0.,0.]]
                p=sm(center)
                rows=sm(xhat+np.pad(alpha*R,((0,0),(0,2))))
                tru=rows.mean(0)
                ordinary=np.array([.25,0.,0.,-.25])[codes]
                mods={'uncorrected':sm(xhat),'half_cell':sm(xhat+alpha*np.r_[ordinary,[0.,0.]]),
                      'count':p,'count_diag':sm(center+(.5-p)*np.diag(st)),
                      'count_full':sm(center+corr(p,st))}
                cases.append(dict(counts=counts,law=law,alpha=alpha,
                    max_sem=float(rows.std(axis=0,ddof=1).max()/np.sqrt(draws)),
                    excess_kl={k:kl(tru,v) for k,v in mods.items()},
                    tv={k:float(abs(tru-v).sum()/2) for k,v in mods.items()}))
    return cases

def group_trials():
    # A single coordinate, independent calibration and synthetic evaluation groups.
    rng=np.random.default_rng(SEED+2)
    cases=[]
    for n in (8,32,128):
        for name in ('uniform','gaussian','bimodal'):
            if name=='uniform':
                x=rng.uniform(-1,1,(4096,n))
            elif name=='gaussian':
                x=rng.standard_normal((4096,n))
            else:
                x=np.where(rng.random((4096,n))>.5,.9,-.9)+.03*rng.standard_normal((4096,n))
            # group-dependent heterogeneity in offsets and scales
            x=x*rng.uniform(.5,2,(4096,1))+rng.normal(size=(4096,1))
            train=minmax(x[:2048],True)
            y,c,a,s=minmax(x[2048:],True);tau=endpoint(c)
            u,v=calibrate(*train,False); mu,m2=calibrate(*train,True)
            sol={'raw':a+s*c, 'fitted_u':a+s*(c+u[c]), 'count_fit':a+s*(c+tau*mu[c]),
                 'count_uniform':a+s*(c+tau*np.array([.25,0.,0.,-.25])[c])}
            ms={k:float(np.mean((z-y)**2)) for k,z in sol.items()}
            cases.append(dict(n=n,law=name,mse=ms,fit_relative=float(ms['count_fit']/ms['fitted_u'])))
    return cases

def main():
    q=dict(seed=SEED,moment_check=exact_ctrl(),code_check=trial_codes(),population=group_trials())
    (ROOT/'minmax_checks.json').write_text(json.dumps(q,indent=2)+'\n',encoding='utf8')
    for r in q['population']:print(r['law'],r['n'],r['fit_relative'])
    for r in q['code_check']:print(r['counts'],r['law'],r['alpha'],[round(x,6) for x in r['tv'].values()])
if __name__=='__main__':main()

