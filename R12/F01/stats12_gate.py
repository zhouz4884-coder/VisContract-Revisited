"""R12 §§10-11. Frozen parent statistics and gates, no model or dataset access."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import hashlib
import itertools
import math
import numpy as np

SEED=6123012
DRAWS=50000
N=48
EPS=1e-10
SD_EPS=1e-12
DRAW_SHA="daca8ecd2703010aabe8ba31d6fd9432143af6553898f50c1db32dbd5ad84374"
POPS=('G','Q')
IMPL=('residual','shift')
STRATA=('single','shared','Q')
FX=('Q_rtn','G_rtn','B_ext','Q_ext')
FB=('RF_ISO','RF_RAW','RT_RAW','ref','clean','cal','AH','AHc')
grid=lambda *spec:tuple('.'.join(k)for k in itertools.product(*spec))
KEYS={
  'FA':grid(POPS,('D00','D11','I','G12','G21','V_given_K')),
  'FC1':grid(POPS,IMPL,('K_given_V','phi_a','phi_m','phi_diff')),
  'FB':grid(STRATA,FB),
  'FC2':grid(POPS,IMPL,('GG_LL','GG_BL','BG_BL','GG_BG')),
  'FX':grid(FX,('I','G12')),
}
def need(ok,*details):
    if not ok:raise ValueError(details)
def vec(x):
    v=np.asarray(x,dtype=np.float64)
    need(v.shape==(N,) and np.isfinite(v).all(),'invalid 48-parent vector',v.shape)
    return v
def exact(x,y,*,rtol=1.e-10,atol=1.e-10):
    np.testing.assert_allclose(x,y,rtol=rtol,atol=atol,equal_nan=False)

@lru_cache(None)
def indices(stratified=True):
    x=np.random.default_rng(SEED).integers(0,24 if stratified else 48,(DRAWS,N),dtype=np.int64)
    if stratified:
        x[:,24:]+=24
        need(hashlib.sha256(x.astype('<i8',copy=False).tobytes(order='C')).hexdigest()==DRAW_SHA,'bad bootstrap fingerprint')
    x.flags.writeable=False
    return x
def save_indices(path):
    p=Path(path)
    if not p.exists():
        with p.open('xb') as stream:np.save(stream,indices(),allow_pickle=False)
    y=np.load(p,allow_pickle=False)
    need(y.dtype==np.dtype(np.int64) and np.array_equal(y,indices()),'shared indices mismatch')
    return DRAW_SHA
@lru_cache(None)
def counts(stratified=True):
    ids=indices(stratified)
    off=N*np.arange(DRAWS,dtype=np.int64)
    w=np.bincount((off[:,None]+ids).ravel(),minlength=DRAWS*N).reshape(DRAWS,N)/N
    w.flags.writeable=False
    return w

def summary(x):
    v=vec(x);loo=(v.sum()-v)/(N-1)
    return dict(value=v.tolist(),mean=float(v.mean()),dev2=float(v[:24].mean()),dev1=float(v[24:].mean()),
                n=N,n_nonzero=int((abs(v)>EPS).sum()),wins=int((v>EPS).sum()),ties=int((abs(v)<=EPS).sum()),
                losses=int((v< -EPS).sum()),loo_min=float(loo.min()),loo_max=float(loo.max()),
                sd_parent=float(v.std(ddof=1)),top_abs=float(abs(v).max()),
                peak_share=float(abs(v).max()/abs(v).sum()) if abs(v).sum()>0 else None)
def missing():
    return {**{k:None for k in ('value','mean','lo','hi','ordinary','dev2','dev1','active','n_nonzero',
            'loo_min','loo_max','n','wins','ties','losses','sd_parent','top_abs','peak_share','bootstrap_sd')},'active':False,'ordinary':[None,None]}
def bootstrap(block,stratified):
    # Center to avoid spurious variance in non-integer constants and stratified constants.
    x=np.stack([vec(y)for y in block],axis=1)
    mu=x.mean(0);err=counts(stratified)@(x-mu)
    sd=err.std(axis=0,ddof=1);active=sd>SD_EPS
    lo,hi=np.quantile(err,[.025,.975],axis=0,method='linear')+mu
    return mu,err,sd,active,lo,hi
def family(name,columns,stratified=True):
    expect=KEYS[name];need(set(columns)<=set(expect),'unexpected family keys',name,set(columns)-set(expect))
    ok=[k for k in expect if columns.get(k)is not None]
    complete=len(ok)==len(expect)
    rows={k:missing()for k in expect};q=None
    if ok:
        mu,err,sd,active,low,high=bootstrap([columns[k]for k in ok],stratified)
        if complete:
            q=float(np.quantile(np.max(abs(err[:,active])/sd[active],axis=1),.95,method='linear'))if active.any()else 0.
        for i,k in enumerate(ok):
            row=summary(columns[k])
            w=q*sd[i]if complete and active[i]else 0.
            row.update(active=bool(active[i]),ordinary=[float(low[i]),float(high[i])],bootstrap_sd=float(sd[i]),
                       lo=float(mu[i]-w)if complete else None,hi=float(mu[i]+w)if complete else None)
            rows[k]=row
    return dict(q=q,complete=complete,rows=rows,n_planned=len(expect),n_observed=len(ok),
                missing=[k for k in expect if k not in ok],stratified=stratified)
def describe(columns,unstratified=True,chunk=40):
    """Descriptive percentile intervals. Never used to replace family simultaneous bounds."""
    ok=[k for k,x in columns.items()if x is not None]
    out={k:summary(x)if x is not None else missing()for k,x in columns.items()}
    for strat in ([True,False]if unstratified else[True]):
        for start in range(0,len(ok),chunk):
            names=ok[start:start+chunk]
            _,err,sd,active,low,high=bootstrap([columns[k]for k in names],strat)
            for j,k in enumerate(names):
                out[k]['ordinary'if strat else'ordinary_unstratified']=[float(low[j]),float(high[j])]
                out[k]['active'if strat else'active_unstratified']=bool(active[j])
            del err
    return out

def fair(u):
    """Parent first, then layout 12/21, K switch, V switch."""
    u=np.asarray(u,dtype=float)
    need(u.shape==(N,2,2,2) and np.isfinite(u).all(),'bad uniform factorial')
    d=u[:,1]-u[:,0]
    g=u[:,:,1,1]-u[:,:,0,0]
    r={'D%d%d'%(k,v):d[:,k,v]for k in range(2)for v in range(2)}
    r.update(G12=g[:,0],G21=g[:,1],I=r['D00']-r['D11'],K_given_V=r['D01']-r['D11'],
             V_given_K=r['D11']-r['D10'],K_first=r['D00']-r['D10'],V_first=r['D00']-r['D01'],
             J_D=r['D11']-r['D10']-r['D01']+r['D00'])
    for i,layout in enumerate(['12','21']):
        y=u[:,i]
        r['interaction_'+layout]=y[:,1,1]-y[:,1,0]-y[:,0,1]+y[:,0,0]
        for k,v in itertools.product((0,1),repeat=2):r['U%s_%d%d'%(layout,k,v)]=y[:,k,v]
    exact(r['I'],g[:,0]-g[:,1]);exact(r['J_D'],r['interaction_21']-r['interaction_12'])
    exact(r['I'],r['V_first']+r['K_given_V']);exact(r['I'],r['K_first']-r['V_given_K'])
    return r

def paths(y,labels=('LL','GL','LG','GG')):
    ll,gl,lg,gg=(vec(y[k]) for k in labels)
    a=gl-ll;b=gg-lg;m=lg-ll;t=gg-gl
    out=dict(a_first=a,a_last=b,m_first=m,m_last=t,a=(a+b)/2,m=(m+t)/2,j=b-a,gain=gg-ll)
    exact(out['a']+out['m'],gg-ll);exact(t-m,b-a)
    return out
def channel(u,z,atol=1e-10):
    u=np.asarray(u,dtype=float);z=np.asarray(z,dtype=float)
    need(z.shape==u.shape==(N,2,2,2),'C1 grid')
    exact(z[:,: ,0,0],u[:,: ,0,1],atol=atol);exact(z[:,:,1,1],u[:,:,1,1],atol=atol)
    p=fair(u);out={}
    for i,label in enumerate(('12','21')):
        y=z[:,i]
        d=paths(dict(LL=y[:,0,0],GL=y[:,1,0],LG=y[:,0,1],GG=y[:,1,1]))
        out.update({k+'_'+label:v for k,v in d.items()})
    a=out['a_12']-out['a_21'];m=out['m_12']-out['m_21']
    out.update(K_given_V=p['K_given_V'],phi_a=a,phi_m=m,phi_diff=a-m,V_first=p['V_first'],
               K_first=p['K_first'],V_given_K=p['V_given_K'],J_D=p['J_D'])
    exact(a+m,p['K_given_V'],atol=4*atol);exact(p['I'],p['V_first']+a+m,atol=4*atol)
    return out

def status(technical,a,robust,mechanism,background,external,positive,unresolved,a22):
    if not technical:return 'INVALID_PENDING_REPAIR','UNASSESSABLE'
    strong=all(mechanism)and external and a22
    if all(a)and all(robust)and any(mechanism)and background:
        return 'GO_CONFIRM','STRONG_CANDIDATE'if strong else'SCOPED_CANDIDATE'
    if any((*a,*positive,*mechanism,background,external,*unresolved)):
        return 'HOLD_SCOPED','NOT_READY'
    return 'STOP_CLAIM','DO_NOT_PURSUE_CURRENT_CLAIM'

def precision(fa):
    """Old-page plug-in paired precision, not power or an instruction to collect observations."""
    rows={}
    for p,k in itertools.product(POPS,('I','G12','D11')):
        key=p+'.'+k;s=fa['rows'][key].get('sd_parent')
        q=fa['q']
        row={'s':s,'n_assumed':96,'q_fa':q,'active':fa['rows'][key]['active']}
        for style,crit in [('ordinary',1.96),('family',q)]:
            if s is None or crit is None:row[style]=None;continue
            row[style]=dict(critical=crit,halfwidth96=crit*s/math.sqrt(96),
                        n_halfwidth2=math.ceil((crit*s/2)**2),n_halfwidth5=math.ceil((crit*s/5)**2))
        rows[key]=row
    return rows

CORE='data isolation pricing archive locks endpoints numeric replication coverage scoring statistics'.split()
class Checks:
    def __init__(self):self.rows=[]
    def test(self,key,x,op,threshold=0.,inputs=None):
        ok=False;gap=None
        if x is not None and threshold is not None:
            gap=float(x)-float(threshold)
            ok={'>':x>threshold,'>=':x>=threshold,'<':x<threshold,'<=':x<=threshold,'==':x==threshold}[op]
        self.rows.append(dict(key=key,value=x,op=op,threshold=threshold,difference=gap,
                              passed=bool(ok),inputs=inputs if inputs else[key]))
        return bool(ok)
    def flag(self,key,x):return self.test(key,bool(x),'==',True)
def preference(row,lower=None):
    lo=row.get('lo');hi=row.get('hi');good=row.get('active')and lo is not None and hi is not None
    if not good:label='UNRESOLVED'
    elif lo>2:label='K'
    elif hi< -2:label='V'
    elif lo>=-2 and hi<=2:label='EQUIVALENT_2'
    else:label='UNRESOLVED'
    flip=bool(good and hi<0 and lower and lower.get('active')and lower.get('lo')is not None and lower['lo']>0)
    return dict(preference=label,strict_flip=flip)

def decide(families,extra,tech):
    """Inputs are fixed family summaries and predeclared point diagnostics. Missing is never zero."""
    check=Checks();test=check.test
    def row(f,k):return families[f]['rows'][k]
    def rule(f,k,stat='lo',op='>',target=0.,active=True,suffix=''):
        z=row(f,k);key=f+'.'+k+'.'+stat
        enabled=not active or stat not in ('lo','hi')or check.flag(key+'.active',z.get('active'))
        return test(key+suffix,z.get(stat),op,target,[key])and enabled
    def pair(f,k):return all([rule(f,k,'dev2'),rule(f,k,'dev1')])
    def aux(key,op='>',target=0.):return test(key,extra.get(key),op,target)
    def share(f,p):
        i=row(f,p+'.I')['mean']
        return test(f+'.'+p+'.retention75',row(f,p+'.G12')['mean'],'>=',None if i is None else .75*i,
                    [f+'.'+p+'.G12.mean',f+'.'+p+'.I.mean'])
    t={k:check.flag('tech.'+k,tech.get(k)is True)for k in CORE}
    t.update({f:check.flag(f+'.complete',families[f]['complete'])for f in ('FA','FC1','FB','FC2')})
    t['internal_matrix']=check.flag('extra.internal_matrix',extra.get('internal_matrix')is True)
    technical=all(t.values())
    A={};R={};M={};B={};X={};a22={};pos={};unknown={};audit={};preferred={};disclose={}
    for p in POPS:
        k=p+'.'
        d0=row('FA',k+'D00');d1=row('FA',k+'D11')
        preferred[p]=preference(d1,d0)
        lower=[rule('FA',k+s)for s in ['D00','I','G12']]
        pos[p]=all(lower[1:])
        unknown[p]=all([rule('FA',k+s,'hi','>=',5,False,'.unresolved')for s in ['I','G12']])
        req=lower+[share('FA',p),test(k+'abs_D11',None if d1['mean']is None else abs(d1['mean']),'<',
                        d0['mean'],['FA.'+k+'D11.mean','FA.'+k+'D00.mean'])]
        for s in ['I','G12']:
            req.extend([rule('FA',k+s,'mean','>=',5),pair('FA',k+s),rule('FA',k+s,'loo_min'),
                        rule('FA',k+s,'n_nonzero','>=',8)])
        if p=='G':req.extend(aux(k+'drop_I_'+m)for m in 'BENM')
        A[p]=all(req)
        g21=row('FA',k+'G21')
        disclose[p]=dict(loss_gt2=test(k+'G21.loss',g21['mean'],'<',-2),
                         cannot_exclude_gt2=g21['lo']is None or test(k+'G21.possible_loss',g21['lo'],'<',-2))
        sensitivity=[aux(k+q)for q in ('ALL_I','ALL_G12','stress_I')]
        soft=aux(k+'soft_I');kl=aux(k+'nkl_I')
        boundary=all([aux(k+x,'<=')for x in ('normal_G12','soft1_G12','nkl_G12')])
        complete=all(extra.get(k+x)is not None for x in ('normal_G12','soft1_G12','nkl_G12','soft_I','nkl_I'))
        R[p]=all(sensitivity)and(soft or kl)and not boundary and complete
        fields={}
        for impl in IMPL:
            z=k+impl+'.'
            fields[impl]={s:rule('FC1',z+s)for s in ['K_given_V','phi_a','phi_m','phi_diff']}
            fields[impl]['m_larger']=rule('FC1',z+'phi_diff','hi','<')
            for s in ['phi_a','phi_m']:
                fields[impl][s+'_both']=pair('FC1',z+s)
        joint=all(fields[h]['K_given_V']for h in IMPL)
        common={s:all(fields[h][s]and fields[h][s+'_both']for h in IMPL)for s in ['phi_a','phi_m']}
        M[p]=joint and any(common.values())
        domination='alpha'if all(fields[h]['phi_diff']for h in IMPL)else'content'if all(fields[h]['m_larger']for h in IMPL)else'unresolved'
        c2={s:all([rule('FC2',k+h+'.'+s)for h in IMPL])for s in ['GG_LL','GG_BL','BG_BL','GG_BG']}
        a22[p]=all([aux(k+'A22_D00')]+[aux(k+'A22_'+s+'_'+d)for s in ('I','G12')for d in ('dev2','dev1')])
        audit[p]=dict(positive=pos[p],unresolved=unknown[p],boundary=boundary,soft_I_positive=soft,nkl_I_positive=kl,
                      mechanism=fields,common=common,dominance=domination,c2=c2,A22=a22[p])
    for p in STRATA:
        k=p+'.'
        ok={s:rule('FB',k+s)for s in FB}
        recovered=ok['RF_ISO']and ok['RT_RAW']
        context=all(ok[s]for s in ['RF_RAW','ref','clean','cal'])
        nonpos=rule('FB',k+'RT_RAW','hi','<=')
        hc_nonpos=rule('FB',k+'AHc','hi','<=')
        bdetail=dict(recovery=recovered,background=context,mainly_compensation=context and nonpos,
                     coexist=recovered and context,high_reference_changed=ok['AH']and hc_nonpos,
                     T_unidentified=not(ok['RT_RAW']or nonpos))
        for name,keys in [('recovery',['RF_ISO','RT_RAW']),('background',['RF_RAW','ref','clean','cal'])]:
            agrees=all([aux('FBP.'+k+s+'.'+d)for s in keys for d in ('dev2','dev1')])
            bdetail['P_exploratory_'+name]=bdetail[name]and agrees
        B[p]=bdetail
    b=any(z['recovery']or z['background']for z in B.values())
    for p in FX:
        q=[aux('FX.'+p+'.D00'),share('FX',p)]+[x for s in ('I','G12')for x in [rule('FX',p+'.'+s),pair('FX',p+'.'+s)]]
        if p.endswith('_ext'):q.append(check.flag('tech.external_verified',tech.get('external_verified')is True))
        X[p]=all(q)
    rt=X['Q_rtn']or X['G_rtn'];ext=X['B_ext']or X['Q_ext']
    sv=[aux('S.diff','>=',3),aux('S.dev2'),aux('S.dev1'),aux('S.B14')]
    direction={p:all([aux('D.'+p+'.'+k+'.'+d)for k in ('E','RF')for d in ('dev2','dev1')])for p in STRATA}
    triggers={'D':any(direction.values()),'S':all(sv)}
    verdict,potential=status(technical,A.values(),R.values(),M.values(),b,rt or ext,pos.values(),unknown.values(),any(a22.values()))
    facts=dict(A=A,R=R,M=M,B=b,X_rtn=rt,X_external=ext)
    return dict(verdict=verdict,publication_potential=potential,technical_valid=technical,**facts,
           triggers=triggers,trigger_D_by_stratum=direction,checks_T=t,checks_population=audit,
           checks_FB=B,checks_FX=X,preference=preferred,G21_disclosure=disclose,
           thresholds=check.rows,failed_checks=[r['key']for r in check.rows if not r['passed']],
           n_cal=12,n_dev=48,n_independent=0,blind_accessed=False,sample_size=precision(families['FA']))
