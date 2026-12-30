"""Independent R12 numerical audit. Only numpy and Python stdlib are required."""
import hashlib
from itertools import product
import numpy as np

SEED=6123012
N=48
HALF=24
B=50000
ZERO=1e-10
SD_TOL=1e-12
STAMP='daca8ecd2703010aabe8ba31d6fd9432143af6553898f50c1db32dbd5ad84374'

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def stamp(x):
    return hashlib.sha256(np.asarray(x,dtype='<i8',order='C').tobytes()).hexdigest()

def paired_indices(stratified=True):
    m=HALF if stratified else N
    a=np.random.default_rng(SEED).integers(0,m,size=(B,N),dtype=np.int64)
    if stratified:
        a[:,HALF:] += HALF
        require(stamp(a)==STAMP,'wrong stratified random stream')
    return a

def design(idx,stratified=True):
    """Distribution of each resample as parent counts. No refitting."""
    idx=np.asarray(idx)
    require(idx.shape==(B,N) and idx.dtype.kind=='i' and idx.dtype.itemsize==8,'index dimensions')
    require(idx.min()>=0 and idx.max()<N,'parent index out of range')
    if stratified:
        require(stamp(idx)==STAMP and idx[:,:HALF].max()<HALF<=idx[:,HALF:].min(),'paired chronology')
    else:
        require(np.array_equal(idx,paired_indices(False)),'unstratified index mismatch')
    # A row-count matrix is algebraically equivalent to sampling 48 rows and averaging.
    y=np.zeros((B,N),dtype=np.int8)
    np.add.at(y,(np.arange(B)[:,None],idx),1)
    require(np.all(y.sum(1)==N),'incorrect parent multiplicity')
    return y.astype('float64')

def moments(matrix,counts):
    x=np.asarray(matrix,dtype='float64')
    require(x.ndim==2 and x.shape[0]==N and x.shape[1]>0 and np.isfinite(x).all(),'incomplete family')
    center=x.mean(0)
    # Shift by the observed mean first. Avoid cancellation for noninteger constants.
    dev=(counts@(x-center))/N
    sd=np.sqrt(np.sum((dev-dev.mean(0))**2,axis=0)/(B-1))
    active=sd>SD_TOL
    if active.any():
        maxz=np.max(np.abs(dev[:,active])/sd[active],axis=1)
        q=float(np.quantile(maxz,.95,method='linear'))
    else:
        q=0.
    plain=np.quantile(dev,[.025,.975],axis=0,method='linear')+center
    half=sd*active*q
    return dict(mean=center,sd=sd,active=active,q=q,plain=plain,
                lo=center-half,hi=center+half)

def family(x,idx):
    """Contract fixture interface; primary code is not imported."""
    return moments(x,design(idx))

POPS=('G','Q')
IMPL=('residual','shift')
STRATA=('single','shared','Q')
XGROUPS=('Q_rtn','G_rtn','B_ext','Q_ext')
KEYS={
    'FA':(POPS,('D00','D11','I','G12','G21','V_given_K')),
    'FC1':(POPS,IMPL,('K_given_V','phi_a','phi_m','phi_diff')),
    'FB':(STRATA,('RF_ISO','RF_RAW','RT_RAW','ref','clean','cal','AH','AHc')),
    'FC2':(POPS,IMPL,('GG_LL','GG_BL','BG_BL','GG_BG')),
    'FX':(XGROUPS,('I','G12'))
}
EXPECTED={name:tuple('.'.join(v) for v in product(*parts)) for name,parts in KEYS.items()}

def desc(v):
    v=np.asarray(v,dtype='float64')
    require(v.shape==(N,) and np.all(np.isfinite(v)),'48 finite parent values required')
    omit=(v.sum()-v)/(N-1)
    nz=int((np.abs(v)>ZERO).sum())
    return dict(value=v.tolist(),n_nonzero=nz,wins=int((v>ZERO).sum()),losses=int((v< -ZERO).sum()),
                ties=N-nz,n=N,mean=float(v.mean()),dev2=float(v[:HALF].mean()),dev1=float(v[HALF:].mean()),
                loo_min=float(omit.min()),loo_max=float(omit.max()))

def summarize(name,column_data,counts):
    expected=EXPECTED[name]
    require(set(column_data).issubset(expected),'unknown ID in '+name)
    fields=[k for k in expected if column_data.get(k) is not None]
    complete=len(fields)==len(expected)
    missing=[k for k in expected if k not in fields]
    data=np.column_stack([column_data[k] for k in fields]) if fields else None
    estimates=moments(data,counts) if fields else None
    full=dict.fromkeys(expected)
    for j,k in enumerate(fields):
        base=desc(data[:,j])
        base.update(mean=float(estimates['mean'][j]),sd=float(estimates['sd'][j]),
                    active=bool(estimates['active'][j]),ordinary=estimates['plain'][:,j].tolist(),
                    lo=float(estimates['lo'][j]) if complete else None,
                    hi=float(estimates['hi'][j]) if complete else None)
        full[k]=base
    for k in missing:
        full[k]=dict(value=None,n=0,n_nonzero=None,wins=None,losses=None,ties=None,mean=None,dev2=None,
                     dev1=None,loo_min=None,loo_max=None,sd=None,active=False,ordinary=[None,None],lo=None,hi=None)
    return dict(rows=full,complete=complete,q=estimates['q'] if complete else None,missing=missing)

def families(columns,counts):
    require(set(columns).issubset(EXPECTED),'unsupported family')
    return {name:summarize(name,columns.get(name,{}),counts) for name in EXPECTED}

def route(technical,a,robust,mechanism,background,external,positive,unresolved,a22):
    if not technical:
        return 'INVALID_PENDING_REPAIR','UNASSESSABLE'
    if all(a) and all(robust) and any(mechanism) and background:
        level='STRONG_CANDIDATE' if all(mechanism) and external and a22 else 'SCOPED_CANDIDATE'
        return 'GO_CONFIRM',level
    if background or external or any(mechanism) or any(a) or any(positive) or any(unresolved):
        return 'HOLD_SCOPED','NOT_READY'
    return 'STOP_CLAIM','DO_NOT_PURSUE_CURRENT_CLAIM'
