"""R11 independent endpoint-to-verdict reconstruction from 48-parent score arrays.
No model, labels, discovery, previous-sample outcomes, or primary-analysis imports.
The main predictions come directly from the pre-DEV local lock, never from scores.
Revision b affects the negative exit only. Preserve any positive external boundary.
Evaluate technical completeness for a negative result on relevant primary endpoints,
not unrelated checks. Keep all original diagnostics, including unclosed endpoints.
"""
import csv
from functools import lru_cache
from pathlib import Path
import hashlib
import itertools
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent
LOCK_SHA='9092d63f94205df102fa8fa2c8425ad5b642527ebb368ccdfc57a8726294e1a0'
SEED=6122911
EPS=1e-10
ATOL=1e-8
N=48
G={t+'_rot':1/4 for t in 'BENM'}
BE={'B_rot':.5,'E_rot':.5}
QR={'Q_rot':1.}
GR={'B_rtn':.5,'M_rtn':.5}
QX={'Q_rtn':1.}
X={'Q_rot':1/3,'B_rtn':1/6,'M_rtn':1/6,'Q_rtn':1/3}
CELLS=tuple(G)+tuple(X)
LENS={'B':3,'E':4,'N':4,'M':4,'Q':7}
ROUTES=('residual','shift')
SPECS=[(G,'I'),(BE,'H_residual'),(BE,'H_shift'),(QR,'I'),(G,'R'),(QR,'R'),(GR,'R'),(QX,'R'),
       (X,'T_R'),(X,'T_P'),(X,'reverse_R'),(X,'reverse_P')]

def require(ok,*msg):
    if not ok:raise ValueError(msg)

def read_lock():
    p=HERE/'predictions.local.lock.json'
    require(p.resolve(strict=True)==p and p.is_file(),'lock path')
    blob=p.read_bytes()
    require(hashlib.sha256(blob).hexdigest()==LOCK_SHA,'unrecognized prediction lock')
    lock=json.loads(blob)
    require(set(lock['cells'])==set(CELLS),'frozen unit coverage')
    return lock['cells']

def ids(parents):
    require(len(parents)==N,'expected 48 parents')
    names=[r['parent']if isinstance(r,dict)else r for r in parents]
    require(len(set(names))==N and all(isinstance(i,(str,int)) and str(i) for i in names),'duplicate/invalid parent')
    return names

def yes(u,key,panel):
    raw=u.get(key,False)
    if isinstance(raw,dict):raw=raw.get(panel,False)
    if isinstance(raw,str):return raw=='CLOSED_NATIVE'
    return isinstance(raw,(bool,np.bool_)) and bool(raw)

def value(d,n,m,allow_missing=False):
    e=d.get(n,{})
    available={'0':['LS','RTN','original','ORIG'],'-C':['NEG','NEG_C','negative','−C'],
               'ZERO':['zero'],'ORACLE':['oracle']}
    raw=e.get(m)
    if raw is None:
        for k in available.get(m,()):
            if k in e:raw=e[k];break
    if raw is None:
        if allow_missing:return None
        raise KeyError((n,m))
    x=np.asarray(raw,dtype=np.float64)
    require(x.shape==(48,),n,m,'wrong parent axis',x.shape)
    if not np.isfinite(x).all():
        if allow_missing:return None
        raise KeyError((n,m,'nonfinite or missing'))
    require(np.min(x)>=-EPS and np.max(x)<=100+EPS,n,m,'U outside percentage range')
    return x

def weighted(table,weights,metric):
    return np.asarray([math.fsum(w*table[tag][metric][j] for tag,w in weights.items())for j in range(N)])

def subsetmean(a,ii):
    require(len(ii)>0,'empty selection')
    return np.asarray([math.fsum(a[i,j]for i in ii)/len(ii) for j in range(N)])

def bygroup(rows,lo,hi):
    return subsetmean(rows,hi)-subsetmean(rows,lo)

def endpoints(bank):
    d={};flags={}
    get=lambda n,m:value(bank,n,m)
    x12=get('12','0');x21=get('21','0')
    y12=get('12','IP');y21=get('21','IP')
    d.update(I=(y12-x12)-(y21-x21),gain12=y12-x12,gain21=y21-x21,D0=x21-x12,DIP=y21-y12)
    for branch in ROUTES:
        flags[branch]=True
        for state in ('00','10','01','11'):
            try:
                q=get('12',branch+state);z=get('21',branch+state)
            except KeyError:
                flags[branch]=False
                continue
            d[branch+state]=z-q
            if state in ('00','11'):
                for a,b in [(q,x12 if state=='00'else y12),(z,x21 if state=='00'else y21)]:
                    flags[branch]&=bool(np.max(np.abs(a-b))<=EPS)
        if all(branch+k in d for k in ('00','10','01','11')):
            a,b,c,e=[d[branch+k]for k in ('00','10','01','11')]
            d['H_'+branch]=c-b
            d['distance_'+branch]=np.abs(c-e)-np.abs(b-e)
            d['C_alpha_'+branch]=((a-b)+(c-e))/2.
            d['C_m_'+branch]=((a-c)+(b-e))/2.
            d['I_'+branch]=a-e
            require(np.max(np.abs(d['I_'+branch]-d['C_alpha_'+branch]-d['C_m_'+branch]))<ATOL,'two-order sum')
    return d,flags

def panel_stats(source,panel,pred,ng):
    high=value(source,panel+'_H','0')
    cols=lambda rule:np.stack([value(source,panel+'_K'+str(i),rule)for i in range(ng)])
    raw=cols('0');after=cols('C')
    R=after-raw
    P=high[None,:]-after
    initial=high[None,:]-raw
    require(np.abs(R+P-initial).max()<=ATOL,panel,'decomposition')
    sign=np.ones(ng)
    for key in ('R','P'):
        arr=np.asarray(pred[key],np.float64)
        require(arr.shape==(ng,) and np.isfinite(arr).all(),panel,'prediction length',key)
    a,b=[list(map(float,pred[k]))for k in ['R','P']]
    def extrema(x):
        return ([j for j,u in enumerate(x)if u-min(x)<=EPS],[j for j,u in enumerate(x)if max(x)-u<=EPS])
    ar,br=extrema(a);ap,bp=extrema(b)
    pairs=[]
    for i,j in itertools.combinations(range(ng),2):
        x,y=(i,j)if a[i]>=a[j]else(j,i)
        if a[x]-a[y]>EPS and b[y]-b[x]>EPS:pairs.append((x,y))
    t_r=bygroup(R,ar,br)
    # Independent route: score the two deployment choices themselves.
    t_p=subsetmean(after,ap)-subsetmean(after,bp)
    require(np.abs(t_p-bygroup(P,ap,bp)).max()<=ATOL,panel,'choice identity')
    mean_after=subsetmean(after,range(ng))
    out=dict(R=subsetmean(R,range(ng)),P0=subsetmean(initial,range(ng)),PC=subsetmean(P,range(ng)),
             T_R=t_r,T_P=t_p,chosen_minus_mean=subsetmean(after,ap)-mean_after)
    if pairs:
        i,j=zip(*pairs)
        out['reverse_R']=subsetmean(R,i)-subsetmean(R,j)
        out['reverse_P']=subsetmean(after,i)-subsetmean(after,j)
    else:out['reverse_R']=np.zeros(N);out['reverse_P']=np.zeros(N)
    for name,code in [('negative','-C'),('avg1','AVG1'),('oracle','ORACLE'),('ip1','IP1'),('const1','CONST1')]:
        try:out['C_minus_'+name]=mean_after-subsetmean(cols(code),range(ng))
        except KeyError:pass
    if panel=='A22':
        try:
            v=np.stack([value(source,panel+'_V'+str(i),'0')for i in range(ng)])
            out['V_minus_K_raw']=subsetmean(v-raw,range(ng));out['V_minus_K_C']=subsetmean(v-after,range(ng))
        except KeyError:pass
    return out,dict(reverse=pairs,r_hi=br,r_lo=ar,p_hi=bp,p_lo=ap,n_reverse=len(pairs),r_all_tied=len(ar)==len(a),p_all_tied=len(ap)==len(b))

@lru_cache(None)
def sampling(stratified):
    # Convert independently generated multinomial draws to counts of each original document.
    n=24 if stratified else 48
    ix=np.random.default_rng(SEED).integers(0,n,(50000,48))
    if stratified:ix[:,24:]+=24
    ticks=np.arange(50000,dtype=np.int64)[:,None]*48
    return np.bincount((ix+ticks).ravel(),minlength=50000*48).reshape(-1,48).astype(np.float64)

def ranges(x):
    ys=[]
    for strat in [False,True]:
        rep=np.einsum('ij,j->i',sampling(strat),x)/48
        q=np.quantile(rep,[.025,.975,.025/12,1-.025/12])
        ys.extend([q[:2].tolist(),q[2:].tolist()])
    return ys

def signed_sensitivity(x):
    z=np.asarray([t for t in x if abs(t)>EPS]);n=len(z);exact=n<=18
    total=2**n if exact else 100000
    gen=np.random.default_rng(SEED)
    hit=0;observed=abs(math.fsum(z))
    for i in range(0,total,4096):
        end=min(total,i+4096)
        bits=((np.arange(i,end)[:,None]>>np.arange(n))&1)if exact else gen.integers(0,2,size=(end-i,n),dtype=np.int8)
        vals=(2*bits-1)@z
        hit+=int(np.count_nonzero(abs(vals)>=observed-EPS))
    return dict(p=hit/total if exact else (hit+1)/(total+1),exact=exact,count=total)

def describe(x,usable,full=True):
    x=np.asarray(x,dtype=np.float64)
    require(x.shape==(48,)and np.isfinite(x).all(),'complete contrast required')
    total=math.fsum(x);n=48
    ordinary,adjusted,split,split_adj=ranges(x)
    pos=sum(int(t>EPS)for t in x);neg=sum(int(t< -EPS)for t in x);changed=pos+neg
    sub=[math.fsum(x[:24])/24,math.fsum(x[24:])/24]
    drops=[(total-v)/47 for v in x]
    minimum=min(drops);maximum=max(drops)
    stable=adjusted[0]>0 and changed>=8 and min(sub)>0 and minimum>0
    out=dict(available=True,technical_valid=bool(usable),mean=total/n,ordinary=ordinary,adjusted=adjusted,
             stratified_ordinary=split,stratified_adjusted=split_adj,dev2_dev1=sub,
             n_nonzero=changed,wins=pos,losses=neg,ties=n-changed,min_loo=float(minimum),max_loo=float(maximum),
             top=int(np.argmax(np.abs(x))),stable_numeric=bool(stable),robust=bool(stable and usable))
    if full:
        out.update(by_parent=x.tolist(),loo=list(map(float,drops)),signflip=signed_sensitivity(x))
    return out


def all3(*items):
    return False if False in items else None if None in items else True
def any3(*items):
    return True if True in items else None if None in items else False
def gt(x):return bool(x>0)

def combine_valid(parts,metric,flags):
    return all(flags[n].get(metric,False)for n in parts)

def gate(primary,detail,numerical,complete,unknown,boundary_confirmed=False):
    """Three-valued conjunction. Unknown matters only in a reachable decision path."""
    def p(i):return primary[str(i)]
    def valid(i):return p(i)['available']and p(i)['technical_valid']
    def qualifies(i,floor):
        if not valid(i):return None
        return bool(p(i)['robust'] and p(i)['mean']>=floor)
    def q(x):return gt(x)if x is not None else None
    def yespair(tags,field):
        if not combine_valid(tags,field,numerical):return None
        return gt(np.mean(weighted(detail,tags,field)))
    def trials(i,tags):
        return all3(qualifies(i,2),yespair(tags,'C_minus_negative'))
    up12=support=None
    if valid(1):
        change=weighted(detail,G,'gain12')
        up12=bool(math.fsum(change[:24])>0 and math.fsum(change[24:])>0 and math.fsum(change)>0)
        support=bool(sum(math.fsum(detail[t]['I'])>0 for t in G)>=3)
    F=all3(qualifies(1,5),up12,support)
    M=all3(F,qualifies(2,0),qualifies(3,0),*(yespair(BE,'distance_'+k)for k in ROUTES))
    A=trials(5,G)
    E={'4':qualifies(4,5),'6':trials(6,QR),'7':trials(7,GR),'8':trials(8,QX)}
    direction=all3(*(yespair(t,k)for t in (QR,GR)for k in ['T_R','T_P']))
    coverage=bool(sum(len(unknown[t]['A150']['reverse'])>0 for t in X)>=2)if all(t in unknown and 'A150'in unknown[t]for t in X)else None
    P=all3(qualifies(9,1),qualifies(10,1),qualifies(11,0),qualifies(12,0),
           direction,coverage,yespair(X,'chosen_minus_mean'))
    q_extra={}
    for route in ROUTES:
        k='H_'+route;t='Q_rot'
        if numerical[t].get(k,False):
            h=describe(detail[t][k],True,False)
            q_extra[route]=bool(h['mean']>0 and h['ordinary'][0]>0)
        else:q_extra[route]=None
    pred=all3(M,A,P,E['6'],E['7'])
    rec=all3(A,any3(E['6'],E['7'],E['8']))
    ext=all3(E['4'],*q_extra.values())
    mech=all3(M,any3(rec,ext))
    def below(i,y):
        return bool(p(i)['adjusted'][1]<y)if valid(i)else None
    no1=all3(below(1,5),*(False if E[k]is True else True if E[k]is False else None for k in ['6','7','8']),
             False if P is True else True if P is False else None)
    no2=all3(below(4,5),*(below(i,2)for i in [6,7,8]),below(9,1),below(10,1))
    # The negative exit in Goal section 8 requires absence of supported external
    # boundaries. E4 is logically independent of the threshold tests in no1.
    # A measured positive E4, E6, E7 or E8 cannot be treated as a failed boundary.
    supported=[k for k in ('4','6','7','8')if E[k] is True]
    if bool(boundary_confirmed):
        supported.append('confirmed_control')
    # Separate the overall audit completeness from the set needed to exclude
    # useful effects. Once F has definitely failed, fixing either H branch cannot
    # restore M or a GO. A22 and other nonprimary checks remain in the problem log.
    required=[n for n in range(1,13)if not (n in (2,3) and F is False)]
    unavailable=[n for n in required if not valid(n)]
    negative_allowed=not supported and not unavailable
    if pred is None:
        verdict='TECHNICAL_BLOCK'
    elif pred:
        verdict='GO_PREDICTIVE'
    elif mech is None:
        verdict='TECHNICAL_BLOCK'
    elif mech:
        verdict='GO_MECHANISM'
    elif negative_allowed and any3(no1,no2) is True:
        verdict='NO_GO_STANDALONE'
    else:
        verdict='HOLD_SCOPED'
    return dict(verdict=verdict,flags=dict(F=F,M=M,A=A,P=P,E=E),
        routes=dict(prediction=pred,recovery=rec,rot_q=ext,mechanism=mech,no1=no1,no2=no2),
        negative_review=dict(all_complete=bool(complete),required=required,unavailable=unavailable,
                             supported_boundary=supported,eligible=negative_allowed,
                             no_go_condition=any3(no1,no2) is True),
        gate_details=dict(four_unit_support=support,positive_both_batches=up12,positive_qr_gr=direction,
                          two_external_reverse=coverage,selected_above_mean=yespair(X,'chosen_minus_mean'),Q_H=q_extra))

def _audit_prediction(data,pinned,key,n,k):
    v=pinned[key]['pred'][n]['main']
    x=data.get('pred',{}).get(n,{}).get('main')
    if x is not None:
        for field in ['R','P']:
            a=np.asarray(x[field],np.float64);b=np.asarray(v[field],np.float64)
            require(a.shape==b.shape==(k,)and np.max(abs(a-b))<=1e-13,'changed frozen score',key,n,field)
    return v

def _charge(u,panel,ng):
    pay=u.get('bytes')
    if not pay:return
    groups=[panel+'_K'+str(i)for i in range(ng)]
    if panel=='A22':groups += [panel+'_V'+str(i)for i in range(ng)]
    if not all(t in pay for t in groups+[panel+'_H']):return
    grid=np.asarray([pay[g]for g in groups])
    hi=np.asarray(pay[panel+'_H'])
    require(grid.shape==(len(groups),48)and np.isfinite(grid).all() and (grid>0).all(),'bad file lengths')
    require(np.equal(grid,grid[:1]).all() and (hi>grid[0]).all(),'price mismatch in action panel',panel)

def _checkgroups(tag,u):
    n=LENS[tag[0]]
    if 'groups'in u:
        true={'B':[[4],[9],[14]],'N':[[4],[9],[14],[19]],'M':[[4],[9],[14],[19]],'E':[[5],[11],[17],[23]],
              'Q':[list(range(i,i+4))for i in range(0,28,4)]}
        require([list(g)for g in u['groups']]==true[tag[0]],tag,'physical group mismatch')
    return n

def frame(data,pinned,full=True):
    checked_ids=ids(data['parents'])
    cells=data['units'];valid={};detail={};metadata={};reason={};boundary={}
    pending=set(tuple(s)for s in data.get('verdict_changed',[]))
    require(set(cells)<=set(CELLS),'unknown cells')
    for tag in CELLS:
        rec=cells.get(tag,{})
        detail[tag]={};valid[tag]={};metadata[tag]={};reason[tag]=[]
        if 'parents'in rec:require(checked_ids==ids(rec['parents']),tag,'parent order')
        if not rec:
            reason[tag].append('missing cell')
            continue
        n=_checkgroups(tag,rec)
        if tag.endswith('_rot'):
            try:
                raw=rec['U']
                ans,flags=endpoints(raw)
                status=yes(rec,'valid','uniform')
                for k,v in ans.items():
                    detail[tag][k]=v
                    valid[tag][k]=status
                closed=all(yes(rec,'closed',t)for t in ('12','21'))and all(flags.values())
                for route in ROUTES:
                    for key in ('H_','distance_','C_alpha_','C_m_','I_'):
                        m=key+route
                        valid[tag][m]=status and closed and m in detail[tag]
                if not closed:reason[tag].append('unverified endpoints')
            except KeyError as e:reason[tag].append('uniform '+str(e))
        for panel in ['A150','A22']:
            chosen=yes(rec,'override',panel)
            bank=rec.get('single',{})if chosen else rec.get('U',{})
            pred=_audit_prediction(rec,pinned,tag,panel,n)
            if not chosen and (tag,panel) in pending:
                reason[tag].append('unresolved change '+panel)
                continue
            try:
                _charge(rec,panel,n)
                vals,info=panel_stats(bank,panel,pred,n)
                info['source']='single'if chosen else 'batch'
                metadata[tag][panel]=info
                ok=yes(rec,'valid',panel) and yes(rec,'controls',panel)
                ctrl=value(bank,panel+'_H','C',True)
                if ctrl is not None:
                    ok=ok and np.max(abs(ctrl-value(bank,panel+'_H','0')))<=EPS
                if not ok:reason[tag].append('unverified '+panel)
                if panel=='A150':
                    for k,v in vals.items():
                        detail[tag][k]=v;valid[tag][k]=bool(ok)
                    if 'C_minus_negative'not in vals:reason[tag].append('missing negative control')
                else:boundary[tag]={k:t.tolist()for k,t in vals.items()}
            except KeyError as e:reason[tag].append(panel+' '+str(e))
    primary={};control={}
    for i,(weights,key)in enumerate(SPECS,1):
        missing=[tag for tag in weights if key not in detail[tag]]
        if missing:
            primary[str(i)]=dict(available=False,technical_valid=False,robust=False,stable_numeric=False,
                           mean=None,ordinary=[None,None],adjusted=[None,None],units_missing=missing)
            continue
        v=weighted(detail,weights,key)
        ok=combine_valid(weights,key,valid)
        z=describe(v,ok,full)
        z['drop_model_descriptive']={}
        for m in sorted({name[0]for name in weights}):
            rest={k:a for k,a in weights.items()if k[0]!=m}
            total=math.fsum(rest.values())
            if total>0:
                z['drop_model_descriptive'][m]=float(np.mean(weighted(detail,rest,key))/total)
        primary[str(i)]=z
    for name,weighted_tags in zip(['G','Qr','Gr','Qx','BE','X'],[G,QR,GR,QX,BE,X]):
        if any(not detail[t]for t in weighted_tags):continue
        items=set.intersection(*(set(detail[t].keys())for t in weighted_tags))
        control[name]={k:float(np.mean(weighted(detail,weighted_tags,k)))for k in sorted(items)}
    complete=all(not x for x in reason.values())and all(p['technical_valid']for p in primary.values())
    decision=gate(primary,detail,valid,complete,metadata,data.get('boundary_confirmed',False))
    return dict(primary=primary,**decision,counts=metadata,controls=control,problems=reason,
           groupwise={tag:{k:v.tolist()for k,v in vals.items()}for tag,vals in detail.items()},A22=boundary,
           parent_order=checked_ids,prelock=LOCK_SHA,epsilon=EPS,seed=SEED)


def comparison(ours,first):
    """Aggregation inputs are not used here. Only compare already-finalized summaries."""
    problems=[];largest=0.;differences=[]
    for k in ('verdict','flags'):
        if ours[k]!=first[k]:problems.append((k,ours[k],first[k]))
    for i in range(1,13):
        a,b=ours['primary'][str(i)],first['primary'][str(i)]
        for k in ['available','technical_valid','stable_numeric','robust','n_nonzero','wins','losses','ties']:
            if k in b and a.get(k)!=b.get(k):problems.append((i,k,a.get(k),b.get(k)))
        if a['mean']is None or b.get('mean')is None:
            if a['mean']!=b.get('mean'):problems.append((i,'mean missing'))
            continue
        for key in ['mean','ordinary','adjusted','stratified_ordinary','stratified_adjusted','dev2_dev1','min_loo','max_loo','by_parent','loo']:
            if key not in a or key not in b:continue
            x=np.asarray(a[key],float);y=np.asarray(b[key],float)
            if x.shape!=y.shape or not np.isfinite(y).all():problems.append((i,key,'invalid shape or nonfinite'));continue
            gap=float(np.max(abs(x-y)))
            largest=max(largest,gap)
            differences.append(dict(id=i,field=key,n=int(x.size),max_abs=gap))
            if gap>ATOL:problems.append((i,key,gap))
    return dict(tolerance=ATOL,max_abs=largest,issues=problems,ok=not problems,differences=differences)

def _save(path,report):
    raw=Path(path)
    require('..' not in raw.parts,'path traversal')
    d=raw.absolute()
    require(d.is_relative_to(HERE)and d.resolve()==d and d!=HERE,'outside R11 run folder')
    d.mkdir(exist_ok=False,parents=True)
    with (d/'summary.json').open('x',encoding='utf-8')as fp:json.dump(report,fp,allow_nan=False,indent=1,ensure_ascii=False)
    with (d/'primary.csv').open('x',encoding='utf-8-sig',newline='')as fp:
        w=csv.writer(fp);w.writerow(['id','mean','lo','hi','lo_adj','hi_adj','dev2','dev1','n_nonzero','wins','losses','ties','min_loo','max_loo','robust'])
        for key,row in report['primary'].items():
            w.writerow([key,row['mean'],*row['ordinary'],*row['adjusted'],*row.get('dev2_dev1',[None,None]),*[row.get(k)for k in ['n_nonzero','wins','losses','ties','min_loo','max_loo','robust']]])
    with (d/'paired.csv').open('x',encoding='utf-8-sig',newline='')as fp:
        w=csv.writer(fp);w.writerow(['parent','batch']+list(report['primary']))
        for j,name in enumerate(report['parent_order']):
            w.writerow([name,'DEV2'if j<24 else'DEV1']+[item.get('by_parent',[None]*N)[j]for item in report['primary'].values()])

def run(data,dest=None,first=None):
    """Rebuild R11 primary contrasts, intervals and final gate; no shared estimator imports."""
    report=frame(data,read_lock())
    if first is not None:report['agreement']=comparison(report,first)
    if dest is not None:_save(dest,report)
    if first is not None and not report['agreement']['ok']:
        raise ValueError(('independent summaries disagree',report['agreement']['issues']))
    return report

if __name__=='__main__':
    import sys
    def local_file(x):
        p=Path(x).absolute()
        require(p.resolve(strict=True)==p and p.is_relative_to(HERE),'input must be a run-local scored JSON')
        return json.loads(p.read_bytes())
    r=run(local_file(sys.argv[1]),dest=sys.argv[2],first=local_file(sys.argv[3])if len(sys.argv)>3 else None)
    print(r['verdict'],r['flags'],r.get('agreement',{}).get('max_abs'))

