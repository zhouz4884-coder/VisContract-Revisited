"""R12 second route. Input = iterable of anonymous numerical records and technical flags.
No import of first-route code. Does not open paths, load datasets or read aggregate results.
"""
import math
from itertools import product
import numpy as np
from second12_family import (IMPL,STRATA,paired_indices,stamp,design,require,
                             families,family,desc,N,HALF,ZERO)
from second12_gate import judge

GROUPS={'B':3,'E':4,'N':4,'M':4,'Q':7}
REPS={'B':(0,2),'E':(2,3),'Q':(4,6)}
GEM='BENM'
ROT=tuple(s+'_rot' for s in GROUPS)
RTN=('B_rtn','M_rtn','Q_rtn')
CORE=ROT+RTN
EXT=('B_kivi','Q_kivi')
QUAD=('00','10','01','11')
FLDS=('cell','panel','scope','group','background','layout','decoder','mask','donor','impl')
CHECKS=('data','isolation','pricing','archive','locks','endpoints','numeric','replication','coverage','scoring','statistics')

def key(c,p='A',b='12',r='-',d='FIT',g='-',e='-',u='-',i='native',s='GLOBAL'):
    return (c,p,s,str(g),e,b,d,r,u,i)

def contract():
    """Independent schema expansion of all fixed P0 menus, omitting optional raw Q diagnostics."""
    for c in CORE:
        isrot=c in ROT
        yield key(c,b='BF',r='00',d='BF')
        yield key(c,b='22',r='11',d='22self')
        for b,r in product(('11','12','21','22'),QUAD):
            yield key(c,b=b,r=r)
            if b in ('12','21'):
                yield key(c,b=b,r=r,s='ALL')
                if isrot: yield key(c,b=b,r=r,d='FIX')
        for b in ('12','21'):
            for d,r in [('soloK','10'),('soloV','01'),('stress','11')]:
                yield key(c,b=b,r=r,d=d)
            if isrot:
                for d in ('IP','CONST12'):yield key(c,b=b,r='10',d=d)
                if c[0] in 'BQ':
                    for d in ('NORM','IPboth'):yield key(c,b=b,r='11',d=d)
                for i,u in product(('res','shift'),('LL','LG','GL','GG')):
                    yield key(c,'C1',b,u=u,i=i)
            else:
                for d,r in [('C','10'),('ZERO','00')]:yield key(c,b=b,r=r,d=d)
            for g in range(GROUPS[c[0]]):
                for r in QUAD:yield key(c,'A22',b,r,g=g)
                yield key(c,'A22',b,'10' if b=='12' else '01','target',g)
                if not isrot:
                    for d,r in [('C','10'),('ZERO','00')]:yield key(c,'A22',b,r,d,g)
                elif b=='12':
                    for d in ('CONST1','ORACLE'):yield key(c,'A22',b,'10',d,g)
                    for i,u in product(('res','shift'),('LL','LG','GL','GG','BL','BG')):
                        yield key(c,'C2',b,d='CONST1',g=g,u=u,i=i)
                    for e,d in product(('ISO','CLEAN','RAW','CAL'),('L','G','P','T','H','Hc')):
                        yield key(c,'B',b,d=d,g=g,e=e)
                elif g in REPS.get(c[0],()):
                    for e,d,r in product(('CLEAN','RAW'),('T','H','Kfit'),('00','01')):
                        yield key(c,'V',b,r,d,g,e)
    for c in EXT:
        yield key(c,'X','BF','00','BF',s='ALL')
        yield key(c,'X','22','00',s='ALL')
        for b,r in product(('24','42'),QUAD):
            yield key(c,'X',b,r,s='ALL')

def read(rows):
    data={};parents={};ids=set()
    for row in rows:
        j=int(row['j'])
        require(0<=j<N and row['split']==('DEV2' if j<HALF else 'DEV1'),'split index')
        parent=row['anonymous_parent']
        require(isinstance(parent,str) and len(parent)==64 and parents.setdefault(j,parent)==parent,'parent order')
        job=row['execution_id']
        require(isinstance(job,str) and job and job not in ids,'duplicate execution id')
        ids.add(job)
        k=tuple(row[h] for h in FLDS)
        require(row['run']=='F01' and all(isinstance(s,str) and s for s in k),'run or arm key')
        if k not in data:data[k]={}
        require(j not in data[k],'duplicate arm x parent')
        mask=k[1]=='B' and int(k[3]) not in REPS.get(k[0][0],())
        if mask:require(row.get('U') in (None,''),'non-generated B group')
        v={}
        for f in ('U','soft','soft1','cut1','cut2','KL','KL_T','E'):
            a=row.get(f)
            if a in (None,''):continue
            a=float(a)
            require(math.isfinite(a),'non-finite record '+f)
            if f in ('cut1','cut2'):require(a in (0.,1.),'cap')
            if f in ('U','soft','soft1'):require(0.<=a<=100.,'score scale')
            v[f]=a
        data[k][j]=v
    require(len(set(parents.values()))==len(parents),'parent duplicated at distinct positions')
    missing=[];other=[]
    for k in contract():
        c,p,s,g,e,b,d,r,u,i=k
        req=['KL']
        if p=='B':
            req.append('KL_T')
            if d in ('L','G') and e=='ISO':req.append('E')
        if p!='B' or int(g) in REPS.get(c[0],()):
            req.extend(('U','soft','soft1','cut1','cut2'))
        raw=data.get(k,{})
        failed=[f for f in req if len(raw)!=N or any(f not in t for t in raw.values())]
        if failed:(other if c in EXT else missing).append([k,failed])
    def series(k,f='U'):
        arm=data.get(k,{})
        if len(arm)!=N or any(f not in r for r in arm.values()):return None
        return np.array([arm[j][f] for j in range(N)],dtype=float)
    return series,dict(keys=len(data),executions=len(ids),parents=[parents.get(i) for i in range(N)],
                       missing=missing,external_missing=other)

def average(seq):
    a=list(seq)
    if not a or any(x is None for x in a):return None
    return np.mean(np.stack(a),axis=0)
def diff(left,right):
    if left is None or right is None:return None
    return left-right
def comb(*x):
    if any(a is None for a in x):return None
    return np.sum(x,axis=0)
def group(c):return range(GROUPS[c[0]])
def clean_pair(y0,y1):
    return (y0==0)&(y1==0) if y0 is not None and y1 is not None else None

def contrast(read_pair):
    d={r:diff(read_pair(True,r),read_pair(False,r)) for r in QUAD}
    g=[diff(read_pair(k,'11'),read_pair(k,'00')) for k in (False,True)]
    return dict(D00=d['00'],D11=d['11'],I=diff(g[0],g[1]),G12=g[0],G21=g[1],
                V_given_K=diff(d['11'],d['10']))

def fair(a):
    x=np.asarray(a,dtype=float)
    require(x.shape==(48,2,2,2) and np.isfinite(x).all(),'fair grid')
    values=contrast(lambda upper,mask:x[:,int(upper),int(mask[0]),int(mask[1])])
    return np.stack(list(values.values()),axis=1)

def c1_terms(p):
    # For each donor first form low-K minus high-K, then take marginal Shapley differences.
    inc={u:diff(p(False,u),p(True,u)) for u in ('LL','LG','GL','GG')}
    both=diff(inc['GG'],inc['LL'])
    gap=diff(inc['GL'],inc['LG'])
    return dict(K_given_V=both,phi_a=average([both,gap]),
                phi_m=diff(both,gap)/2. if both is not None and gap is not None else None,phi_diff=gap)

def channel(a,y):
    a=np.asarray(a,dtype=float);y=np.asarray(y,dtype=float)
    require(y.shape==a.shape==(48,2,2,2) and np.isfinite(y).all(),'channel grid')
    require(np.array_equal(y[:,:,0,0],a[:,:,0,1]) and np.array_equal(y[:,:,1,1],a[:,:,1,1]),'unclosed endpoints')
    x=c1_terms(lambda hi,arm:y[:,int(hi),int(arm[0]=='G'),int(arm[1]=='G')])
    return np.stack(list(x.values()),axis=1)

def build(series,ext=True):
    columns={k:{} for k in ('FA','FC1','FB','FC2','FX')}
    aux={};fail=[]
    def fill(table,prefix,values):
        columns[table].update({prefix+'.'+k:v for k,v in values.items()})
    def by_model(c,score='U',scope='GLOBAL',stress=False):
        def get(upper,r):
            tag='stress' if stress and r=='11' else 'FIT'
            v=series(key(c,b='21' if upper else '12',r=r,s=scope,d=tag),score)
            return -v if score=='KL' and v is not None else v
        return contrast(get)
    def uncapped(c):
        masks=[series(key(c,r=r),cut) for cut,r in product(('cut1','cut2'),('00','11'))]
        gain=by_model(c)['G12']
        if gain is None or any(m is None for m in masks):return None
        return gain*(np.max(masks,axis=0)==0)
    def a22_result(c):
        return contrast(lambda hi,r:average(series(key(c,'A22','21' if hi else '12',r,g=g)) for g in group(c)))
    def pooled(models,fn):
        blocks=[fn(c) for c in models]
        return {k:average(d[k] for d in blocks) for k in blocks[0]}
    def s1(c,impl):
        def f(hi,u):
            lay='21' if hi else '12'
            z=series(key(c,'C1',lay,u=u,i=impl))
            if u in ['LL','GG']:
                expected=series(key(c,b=lay,r='01' if u=='LL' else '11'))
                if z is None or expected is None or not np.array_equal(z,expected):fail.append('C1 '+c+' '+impl+lay+u)
            return z
        vals=c1_terms(f)
        return vals
    def s2(c,impl):
        def at(g,u):return series(key(c,'C2',d='CONST1',g=g,u=u,i=impl))
        for g in group(c):
            for u,d,r in [('LL','FIT','00'),('GG','CONST1','10')]:
                if not np.array_equal(at(g,u),series(key(c,'A22',r=r,d=d,g=g))):fail.append('C2 '+c+' '+impl+str(g)+u)
        return {k:average(diff(at(i,k[:2]),at(i,k[3:])) for i in group(c))
                for k in ('GG_LL','GG_BL','BG_BL','GG_BG')}

    for pop,cells in [('G',ROT[:-1]),('Q',ROT[-1:])]:
        fill('FA',pop,pooled(cells,by_model))
        for impl in ('res','shift'):
            name=pop+'.'+('residual' if impl=='res' else impl)
            fill('FC1',name,pooled(cells,lambda c:s1(c,impl)))
            fill('FC2',name,pooled(cells,lambda c:s2(c,impl)))
        # Independent descendants of each original 12/21 pair, without conditional filtering.
        for src,fn in [('a22',a22_result),('all',lambda c:by_model(c,scope='ALL')),
                       ('stress',lambda c:by_model(c,stress=True)),('soft',lambda c:by_model(c,'soft')),
                       ('nkl',lambda c:by_model(c,'KL')),('first_soft',lambda c:by_model(c,'soft1'))]:
            for k,v in pooled(cells,fn).items():
                aux[pop+'.'+src+'.'+k]=v
        aux[pop+'.uncapped.G12']=average(uncapped(c) for c in cells)

    for omit in ROT[:-1]:
        aux['drop.'+omit[0]+'.I']=average(by_model(c)['I'] for c in ROT[:-1] if c!=omit)

    def feature(c,g):
        def kl(e,d,metric='KL'):return series(key(c,'B',d=d,g=g,e=e),metric)
        def rec(e,score='KL'):return diff(kl(e,'L',score),kl(e,'G',score))
        raw=rec('RAW')
        tgt=rec('RAW','KL_T')
        return dict(RF_ISO=rec('ISO'),RF_RAW=raw,RT_RAW=tgt,ref=diff(raw,tgt),
                    clean=diff(raw,rec('CLEAN')),cal=diff(raw,rec('CAL')),
                    AH=diff(kl('RAW','H'),kl('RAW','G')),AHc=diff(kl('RAW','Hc'),kl('RAW','G')),
                    E=diff(kl('ISO','G','E'),kl('ISO','L','E')),
                    S=diff(series(key(c,'A22',r='10',d='CONST1',g=g)),series(key(c,'A22',r='00',g=g))))
    st={}
    for strata in STRATA:
        cells=ROT[-1:] if strata=='Q' else ROT[:-1]
        parts={}
        for c in cells:
            jobs=list(group(c))
            if strata=='single':jobs=jobs[:-1]
            if strata=='shared':jobs=jobs[-1:]
            parts[c]=pooled(jobs,lambda g:feature(c,g))
        data=pooled(cells,lambda c:parts[c])
        aux['trigger.D.'+strata]=data.pop('E')
        data.pop('S')
        st[strata]={c:parts[c]['S'] for c in cells}
        fill('FB',strata,data)
    aux['trigger.S']=average(diff(st['shared'][c],st['single'][c]) for c in ROT[:-1])
    aux['trigger.B14']=st['shared']['B_rot']
    for grp,models in [('Q_rtn',('Q_rtn',)),('G_rtn',('B_rtn','M_rtn')),
                       ('B_ext',('B_kivi',)),('Q_ext',('Q_kivi',))]:
        if grp.endswith('_ext'):
            if not ext:continue
            def external(c):
                return contrast(lambda hi,r:series(key(c,'X','42' if hi else '24',r,s='ALL')))
            x=pooled(models,external)
        else:x=pooled(models,a22_result)
        aux['FX.'+grp+'.D00']=x['D00']
        fill('FX',grp,{k:x[k] for k in ('I','G12')})
    return columns,aux,fail

def trigger_values(cols,aux):
    def half(x):
        return x is not None and min(float(x[:24].mean()),float(x[24:].mean()))>0.
    d=any(half(aux['trigger.D.'+s]) and half(cols['FB'][s+'.RF_ISO']) for s in STRATA)
    x=aux['trigger.S']
    b=aux['trigger.B14']
    s=half(x) and float(np.mean(x))>=3. and b is not None and float(np.mean(b))>0.
    return {'D':bool(d),'S':bool(s)}

def run(rows,tech):
    series,report=read(rows)
    valid=all(tech.get(k) is True for k in CHECKS) and not report['missing']
    avail=tech.get('external_complete') is True
    columns,aux,fail=build(series,avail)
    report['endpoint_mismatch']=sorted(set(fail))
    valid=bool(valid and not fail)
    ids=paired_indices()
    fam=families(columns,design(ids))
    other=paired_indices(False)
    robust=families(columns,design(other,False))
    verdict=judge(fam,aux,valid,tech.get('external_verified') is True)
    return dict(families=fam,unstratified=robust,**verdict,triggers=trigger_values(columns,aux),
                input_check=report,aux={k:desc(x) if x is not None else None for k,x in aux.items()},
                resampling_sha256=stamp(ids),unstratified_sha256=stamp(other))
