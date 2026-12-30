"""R12 route two: no data, files or network required beyond the public CPU contract."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import second12 as S
import second12_family as F
from second12_gate import judge
import r12_contract_ref as ref

def ok(v,msg='failed self-test'):
    if not v:raise AssertionError(msg)

def bad(f):
    try:f()
    except ValueError:return
    raise AssertionError('invalid data accepted')

def matrix():
    """Numbers are intentionally synthetic, constructed from only arm labels and row index."""
    for arm in S.contract():
        c,p,s,g,e,b,d,r,u,i=arm
        for j in range(48):
            t=(j%11-5)*.15
            low=b in ('12','24')
            default=35.+t if low else 58.+2*t
            uq=default
            bonus=19.+2*t if low else .5+t
            if p in ('A','X','A22'):
                uq+=bonus*{'00':0.,'10':.85,'01':.1,'11':1.}[r]
                if d=='CONST1':uq=default+(10.+2*t if int(g)==S.GROUPS[c[0]]-1 else 1.+t)
            if p=='C1':uq+=bonus*{'LL':.1,'GL':.8,'LG':.3,'GG':1.}[u]
            if p=='C2':
                adj=(10.+2*t if int(g)==S.GROUPS[c[0]]-1 else 1.+t)
                uq+=adj*{'LL':0.,'GL':.7,'LG':.3,'GG':1.,'BL':.4,'BG':.9}[u]
            if p=='B' and int(g) not in S.REPS.get(c[0],()):uq=None
            loss=3.+t if d=='L' else 1.
            base=dict(zip(S.FLDS,arm))
            yield dict(**base,j=j,run='F01',split='DEV2' if j<24 else 'DEV1',
                       execution_id='.'.join(arm)+f'.{j}',anonymous_parent=f'{j:064x}',U=uq,
                       cut1=0 if uq is not None else None,cut2=0 if uq is not None else None,
                       soft=uq,soft1=uq,KL=loss,KL_T=loss,E=2. if d=='G' else 1.)

def run():
    rng=np.random.default_rng(112)
    peak=0.
    def same(a,b):
        nonlocal peak
        err=float(abs(np.asarray(a,float)-np.asarray(b,float)).max())
        ok(err<1e-8,err)
        peak=max(peak,err)
    idx=ref.paired_indices()
    same(idx,F.paired_indices())
    ok(F.stamp(idx)==F.STAMP)
    ok(tuple(len(F.EXPECTED[k]) for k in ('FA','FC1','FB','FC2','FX'))==(12,16,24,16,8))
    fixture=rng.uniform(0,100,(48,2,2,2))
    y=rng.uniform(0,100,fixture.shape)
    y[:,:,0,0]=fixture[:,:,0,1]
    y[:,:,1,1]=fixture[:,:,1,1]
    same(S.fair(fixture),ref.fair(fixture))
    same(S.fair(fixture[:,::-1])[:,2],-ref.fair(fixture)[:,2])
    same(S.channel(fixture,y),ref.channel(fixture,y))
    same(S.channel(fixture[:,::-1],y[:,::-1]),-ref.channel(fixture,y))
    d=np.column_stack((S.fair(fixture),S.channel(fixture,y),np.ones(48),np.zeros(48)))
    fx=F.family(d,idx)
    for k,v in ref.family(d,idx).items():same(fx[k],v)
    broken=idx.copy();broken[0,2]=39
    bad(lambda:F.family(d,broken))
    bad(lambda:F.family(d[:-1],idx))
    const=F.moments(np.full((48,1),77.111111111),F.design(idx))
    ok(not const['active'][0] and const['q']==0.)
    m=list(S.contract())
    ok(len(set(m))==len(m)==1760)
    ok(set(v[0]for v in m)==set(S.CORE+S.EXT))
    gen=matrix();a,b=next(gen),next(gen)
    bad(lambda:S.read([a,a]))
    bad(lambda:S.read([a,dict(a,execution_id='other')]))
    bad(lambda:S.read([a,dict(b,anonymous_parent=a['anonymous_parent'])]))
    bad(lambda:S.read([a,dict(b,U=float('nan'))]))
    tech={k:True for k in (*S.CHECKS,'external_verified','external_complete')}
    x=S.run(matrix(),tech)
    ok(x['verdict']=='GO_CONFIRM' and x['publication_potential']=='STRONG_CANDIDATE',x['verdict'])
    ok(x['triggers']=={'S':True,'D':True})
    ok(x['input_check']['executions']==1760*48 and not x['input_check']['missing'])
    for fam,keys in F.EXPECTED.items():
        f=x['families'][fam]
        ok(f['complete'] and set(f['rows'])==set(keys))
        vals=[f['rows'][k] for k in keys]
        refcols=ref.family(np.stack([v['value'] for v in vals],axis=1),idx)
        for k in ('lo','hi','active','mean'):same([v[k] for v in vals],refcols[k])
        same(f['q'],refcols['q'])
        same(np.array([v['ordinary'] for v in vals]).T,refcols['plain'])
    ok(x['families']['FA']['rows']['G.G12']['n_nonzero']==48)
    ok(not x['families']['FA']['rows']['G.D11']['active'])
    ok(x['audit']['notes']['G']['orientation']=='UNRESOLVED')
    fam=x['families']
    aux={k:np.asarray(v['value']) for k,v in x['aux'].items()}
    ok(judge(fam,aux,False,True)['verdict']=='INVALID_PENDING_REPAIR')
    t=judge(fam,aux,True,False)
    ok(t['X_rtn'] and not t['X_external'])
    ym={**aux,'G.uncapped.G12':np.zeros(48),'G.first_soft.G12':np.zeros(48),'G.nkl.G12':np.zeros(48)}
    ok(not judge(fam,ym,True,True)['R']['G'])
    partial=F.summarize('FX',{'Q_rtn.I':np.arange(48)},F.design(idx))
    ok(not partial['complete'] and partial['q'] is None)
    ok(partial['rows']['Q_rtn.I']['lo'] is None and partial['rows']['Q_rtn.I']['ordinary'][0]>0.)
    ok(not judge({**fam,'FX':partial},aux,True,True)['X_rtn'])
    for j in range(1<<14):
        bits=[bool(j&(1<<b)) for b in range(14)]
        case=(bits[0],bits[1:3],bits[3:5],bits[5:7],bits[7],bits[8],bits[9:11],bits[11:13],bits[13])
        ok(F.route(*case)==ref.status(*case))
    json.dumps(x,allow_nan=False)
    return dict(synthetic=True,paired_sha256=F.stamp(idx),peak_error=peak,n_primary=12,cells=8,
                verdict_combinations=16384,counts={k:len(v) for k,v in F.EXPECTED.items()},
                synthetic_p0_records=1760*48,complete=True)
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
