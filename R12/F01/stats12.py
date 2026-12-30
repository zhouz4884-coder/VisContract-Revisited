"""R12 first analysis. No score labels, models or paths needed; pass scored records in memory."""
from __future__ import annotations
from collections import defaultdict,Counter
from itertools import product
from pathlib import Path
import csv,json,math,re
import numpy as np
from stats12_gate import (N,EPS,POPS,IMPL,STRATA,FX,FB,KEYS,need,exact,vec,paths,channel,
                          fair,family,decide,describe,summary,preference,save_indices,DRAW_SHA)

SCHEMA='cell panel scope group background layout decoder mask donor impl'.split()
ROT=tuple(m+'_rot'for m in 'BENMQ')
RTN=('B_rtn','M_rtn','Q_rtn')
KIVI=('B_kivi','Q_kivi')
BASE=ROT+RTN
COUNT={'B':3,'E':4,'N':4,'M':4,'Q':7}
RG={'B':(0,2),'E':(2,3),'Q':(4,6)}
MASK=('00','10','01','11')
C1=('LL','GL','LG','GG')
C2=C1+('BL','BG')
ENV=('ISO','CLEAN','RAW','CAL')
NATIVE='res'
GENERATED=('U','KL','soft','soft1','cut1','cut2')
NUMERIC=GENERATED+('first','second','soft2','both','empty1','empty2','KL_T','E')
SPLITS={'dev2':slice(0,24),'dev1':slice(24,48)}
def arm(c,p='A',l='12',d='FIT',m='00',i='-',b='-',a='-',h='native',s='GLOBAL'):
    return (c,p,s,str(i),b,l,d,m,a,h)
def groups(c):return range(COUNT[c[0]])
def representative(c,i):return i in RG.get(c[0],[])
def stratum(c,i):
    return 'Q' if c[0]=='Q'else ('shared'if i==COUNT[c[0]]-1 else'single')
def expected():
    """Each generated key requires all 48 scored parents, never a fractional model."""
    for c in BASE:
        yield arm(c,l='BF',d='BF')
        for l,m in product(('11','12','21','22'),MASK):yield arm(c,l=l,m=m)
        yield arm(c,l='22',d='22self',m='11')
        for l in ['12','21']:
            for m in MASK:yield arm(c,l=l,m=m,s='ALL')
            for d,m in [('soloK','10'),('soloV','01'),('stress','11')]:yield arm(c,l=l,d=d,m=m)
            if c in ROT:
                for m in MASK:yield arm(c,l=l,d='FIX',m=m)
                for d in ['IP','CONST12']:yield arm(c,l=l,d=d,m='10')
                if c[0]in 'BQ':
                    for d in ['NORM','IPboth']:yield arm(c,l=l,d=d,m='11')
                for h,a in product(('res','shift'),C1):
                    yield arm(c,'C1',l,m='-',h=h,a=a)
            else:
                for d,m in [('ZERO','00'),('C','10')]:yield arm(c,l=l,d=d,m=m)
        for i in groups(c):
            for l in ['12','21']:
                for m in MASK:yield arm(c,'A22',l,m=m,i=i)
                yield arm(c,'A22',l,'target','10'if l=='12'else'01',i)
                if c in RTN:
                    for d,m in [('ZERO','00'),('C','10')]:yield arm(c,'A22',l,d,m,i)
            if c not in ROT:continue
            for d in ['CONST1','ORACLE']:yield arm(c,'A22','12',d,'10',i)
            for h,a in product(('res','shift'),C2):
                yield arm(c,'C2','12','CONST1','-',i,a=a,h=h)
            for b,d in product(ENV,['L','G','P','T','H','Hc']):
                yield arm(c,'B','12',d,'-',i,b)
            if representative(c,i):
                for b,d,m in product(('CLEAN','RAW'),('T','H','Kfit'),('00','01')):
                    yield arm(c,'V','21',d,m,i,b)
    for c in KIVI:
        yield arm(c,'X','BF','BF',s='ALL')
        yield arm(c,'X','22',s='ALL')
        for l,m in product(('24','42'),MASK):yield arm(c,'X',l,m=m,s='ALL')
def required(key):
    c,p,_,i,b,_,d,*_=key
    if p!='B':return GENERATED
    return (GENERATED+('KL_T',)if representative(c,int(i))else('KL','KL_T'))+(
         ('E',)if b=='ISO'and d in ('L','G')else())

class Bank:
    def __init__(self,rows):
        self.data={};self.parents=[None]*N;self.ident=set();self.count=0;self.issues=[];self.counts=Counter()
        self.missing=[];self.unplanned=set();self.failures=[];self.closure=[]
        expected_set=set(expected())
        for r in rows:
            j=int(r['j']);need(0<=j<48 and r['run']=='F01'and r['split']==('DEV2'if j<24 else'DEV1'),'parent index',j)
            parent=r['anonymous_parent']
            need(isinstance(parent,str)and re.fullmatch('[0-9a-fA-F]{64}',parent),'anonymous ID shape')
            need(self.parents[j]in (None,parent),'parent conflict',j)
            self.parents[j]=parent
            ex=r['execution_id'];need(isinstance(ex,str)and ex and ex not in self.ident,'execution ID repetition',j)
            self.ident.add(ex)
            k=tuple(r[n]for n in SCHEMA)
            need(all(isinstance(x,str)and x for x in k)and k[0]in BASE+KIVI,'key shape',k)
            if k not in expected_set:self.unplanned.add(k)
            col=self.data.setdefault(k,{'present':np.zeros(N,dtype=bool)})
            need(not col['present'][j],'duplicate task',k,j)
            col['present'][j]=True
            self.count+=1;self.counts[k[1]]+=1
            for field in NUMERIC:
                x=r.get(field)
                if x is None or x=='':continue
                try:v=float(x)
                except (ValueError,TypeError):v=math.nan
                err=(not math.isfinite(v) or (field in ('U','soft','soft1','first','second','soft2')and not 0<=v<=100)
                     or(field in ('both','cut1','cut2','empty1','empty2')and v not in (0.,1.)))
                if err:
                    self.issues.append(dict(key=k,j=j,field=field));continue
                if field not in col:col[field]=np.full(N,np.nan)
                col[field][j]=v
        parents=[x for x in self.parents if x is not None]
        need(len(set(parents))==len(parents),'duplicate parent fingerprint')
        for k in sorted(expected_set):
            absent=[f for f in required(k)if self.read(k,f)is None]
            if absent:
                n=sum(self.data[k]['present'])if k in self.data else 0
                self.missing.append(dict(key=k,fields=absent,n=int(n)))
        self.core_ok=(len(parents)==N and not any(r['key'][0]in BASE for r in self.missing+self.issues))
        self.external_ok=not any(r['key'][0]in KIVI for r in self.missing+self.issues)
    def read(self,k,f='U'):
        if f=='nkl':
            x=self.read(k,'KL')
            return None if x is None else -x
        if f=='cut':
            x=self.read(k,'cut1');y=self.read(k,'cut2')
            return None if x is None or y is None else np.maximum(x,y)
        v=self.data.get(k,{}).get(f)
        return v if v is not None and np.isfinite(v).all()else None
    def check(self,a,b,label,field='U',tol=1e-10):
        if a is None or b is None:return
        diff=float(abs(a-b).max())
        item=dict(key=label,metric=field,max_abs=diff,atol=tol,passed=diff<=tol)
        self.closure.append(item)
        if diff>tol:self.failures.append(item);self.core_ok=False
    def report(self):
        return dict(parents=self.parents,rows=self.count,by_panel=dict(self.counts),keys=len(self.data),
            extra_keys=sorted(self.unplanned),absent=self.missing,invalid=self.issues,
            core_ok=self.core_ok,external_ok=self.external_ok,closure=self.closure,failed=self.failures)

def sub(a,b):return None if a is None or b is None else a-b
def mean(items):
    x=list(items)
    return None if not x or any(a is None for a in x)else np.mean(x,axis=0)
def merge(items):
    ds=list(items)
    return {k:mean(d.get(k)for d in ds)for k in sorted(set().union(*(d.keys()for d in ds)))}
def read_fair(bank,c,p='A',i='-',s='GLOBAL',d='FIT',field='U'):
    labs=['24','42']if p=='X'else['12','21']
    y={l:{m:bank.read(arm(c,p,l,d,m,i,s=s),field)for m in MASK}for l in labs}
    if all(v is not None for x in y.values()for v in x.values()):
        return fair(np.stack([np.stack([y[l][m]for m in ('00','01','10','11')],axis=1)for l in labs],axis=1).reshape(N,2,2,2))
    a,b=[y[l]for l in labs]
    r={'D'+m:sub(b[m],a[m])for m in MASK}
    r.update(G12=sub(a['11'],a['00']),G21=sub(b['11'],b['00']),I=sub(r['D00'],r['D11']),
             V_given_K=sub(r['D11'],r['D10']),K_given_V=sub(r['D01'],r['D11']))
    return r
def c1(bank,c,h,field='U'):
    a=read_fair(bank,c,field=field);rows={}
    for l in ('12','21'):
        y={q:bank.read(arm(c,'C1',l,m='-',a=q,h=h),field)for q in C1}
        for label,m in [('LL','01'),('GG','11')]:
            bank.check(y[label],bank.read(arm(c,l=l,m=m),field),[c,'C1',l,h,label],field,1e-8 if field=='nkl'else 1e-10)
        rows[l]=y
    out={k+'_'+l:v for l in ('12','21')for k,v in rows[l].items()}
    for l,y in rows.items():
        if all(x is not None for x in y.values()):
            out.update({k+'_'+l:v for k,v in paths(y).items()})
    # Also retain estimable margins with missing cells. Completeness still fails T.
    delta={k:sub(rows['12'][k],rows['21'][k])for k in C1}
    at_endpoint=sub(delta['GG'],delta['LL'])
    gap=sub(delta['GL'],delta['LG'])
    pa=pm=None
    if at_endpoint is not None and gap is not None:
        pa=(at_endpoint+gap)*.5;pm=(at_endpoint-gap)*.5
    out.update(K_given_V=at_endpoint,phi_a=pa,phi_m=pm,phi_diff=gap)
    bank.check(at_endpoint,a.get('K_given_V'),[c,'C1',h,'channel_sum'],field,4e-8 if field=='nkl'else 1e-10)
    bank.check(sub(a.get('I'),a.get('V_first')),at_endpoint,[c,'C1',h,'bridge'],field,4e-8 if field=='nkl'else 1e-10)
    return out
def c2(bank,c,i,h,field='U'):
    y={q:bank.read(arm(c,'C2','12','CONST1','-',i,a=q,h=h),field)for q in C2}
    for donor,d,m in [('LL','FIT','00'),('GG','CONST1','10')]:
        bank.check(y[donor],bank.read(arm(c,'A22','12',d,m,i),field),[c,'C2',i,h,donor],field,1e-8 if field=='nkl'else 1e-10)
    r={q:sub(y[q[:2]],y[q[3:]])for q in ('GG_LL','GG_BL','BG_BL','GG_BG')}
    if all(x is not None for x in y.values()):
        exact(r['GG_BL'],r['BG_BL']+r['GG_BG'])
        r.update(paths(y))
    high=bank.read(arm(c,'A22','21',i=i),field)
    r.update(GL_minus_21=sub(y['GL'],high),LG_minus_21=sub(y['LG'],high))
    return {**r,**y}
def background(bank,c,i,d='G'):
    z={}
    for e in ENV:
        r=lambda method,f='KL':bank.read(arm(c,'B','12',method,'-',i,e),f)
        z['RF_'+e]=sub(r('L'),r(d))
        z['RT_'+e]=sub(r('L','KL_T'),r(d,'KL_T'))
        z['ref_'+e]=sub(z['RF_'+e],z['RT_'+e])
        z['AH_'+e]=sub(r('H'),r(d));z['AHc_'+e]=sub(r('Hc'),r(d))
        z['AH_gap_'+e]=sub(z['AH_'+e],z['AHc_'+e])
        if representative(c,i):
            z['U_'+e]=sub(r(d,'U'),r('L','U'))
            for m in ('L','G','P','T','H','Hc'):z['U_'+m+'_'+e]=r(m,'U')
        if e=='ISO':
            z['E']=sub(r(d,'E'),r('L','E'))
            bank.check(z['RF_ISO'],z['RT_ISO'],[c,i,d,'B','ISO'],'KL',1e-8)
    z.update(ref=z['ref_RAW'],clean=sub(z['RF_RAW'],z['RF_CLEAN']),cal=sub(z['RF_RAW'],z['RF_CAL']),
             AH=z['AH_RAW'],AHc=z['AHc_RAW'])
    return z
def per_group(bank,c,i):
    a=read_fair(bank,c,'A22',i)
    if c in ROT:
        a['const_recovery']=sub(bank.read(arm(c,'A22','12','CONST1','10',i)),bank.read(arm(c,'A22','12',i=i)))
    return a

def stack_strata(cell_group):
    out={};levels={}
    for s in STRATA:
        by_cell={}
        for c in ROT:
            keys=[(c,i)for i in groups(c)if stratum(c,i)==s]
            if keys:by_cell[c]=merge(cell_group[k]for k in keys)
        out[s]=merge(by_cell.values())
        levels[s]=by_cell
    return out,levels
def combine(bank,tech):
    arrays={f:{}for f in KEYS}
    details={};aux={};drops={};sp={}
    def put(f,stem,values):
        for key in KEYS[f]:
            if key.startswith(stem+'.'):arrays[f][key]=values.get(key[len(stem)+1:])
    def record(prefix,d):
        for key,val in d.items():details[prefix+'.'+key]=val
    def point(key,x,sl=slice(None)):
        aux[key]=None if x is None else float(x[sl].mean())
    def halves(key,x,sep='.'):
        for batch,sl in SPLITS.items():point(key+sep+batch,x,sl)
    def remove(stem,ds,keys):
        if len(ds)<2:return
        for c in ds:
            dd=merge(ds[t]for t in ds if t!=c)
            for field in keys:
                x=dd.get(field)
                drops[stem+'.'+field+'.drop_'+c]=summary(x)if x is not None else None
    def variants(c):
        x=read_fair(bank,c)
        for field in ('soft','nkl'):
            y=read_fair(bank,c,field=field)
            x[field+'_I']=y['I'];x[field+'_G12']=y['G12']
        y=read_fair(bank,c,s='ALL');x.update(ALL_I=y['I'],ALL_G12=y['G12'])
        x['stress_I']=sub(x['D00'],sub(bank.read(arm(c,l='21',d='stress',m='11')),bank.read(arm(c,d='stress',m='11'))))
        low=[arm(c,m=t)for t in ('00','11')]
        x['soft1_G12']=sub(bank.read(low[1],'soft1'),bank.read(low[0],'soft1'))
        a,b=[bank.read(t,'cut')for t in low]
        x['normal_G12']=None if a is None or b is None or x['G12']is None else x['G12']*(a==0)*(b==0)
        return x
    fa={c:variants(c)for c in ROT}
    a22={(c,i):per_group(bank,c,i)for c in BASE for i in groups(c)}
    agg22={c:merge(a22[c,i]for i in groups(c))for c in BASE}
    for c,r in fa.items():record('A.'+c,r)
    for c,r in agg22.items():record('A22.'+c,r)
    for (c,i),r in a22.items():record('A22.'+c+'.'+str(i),r)
    for p,cells in [('G',ROT[:4]),('Q',ROT[4:])]:
        values=merge(fa[c]for c in cells)
        put('FA',p,values);record('A.'+p,values)
        for k in ['ALL_I','ALL_G12','stress_I','normal_G12','soft1_G12','nkl_G12','soft_I','nkl_I']:
            point(p+'.'+k,values[k])
        if p=='G':
            remove('FA.G',{c:fa[c]for c in cells},['D00','D11','I','G12','G21','V_given_K'])
            for c in cells:point('G.drop_I_'+c[0],mean(fa[x]['I']for x in cells if x!=c))
        b=merge(agg22[c]for c in cells)
        record('A22.'+p,b);point(p+'.A22_D00',b['D00'])
        for field in ('I','G12'):halves(p+'.A22_'+field,b[field],'_')
        for impl,code in zip(IMPL,['res','shift']):
            z={c:c1(bank,c,code)for c in cells}
            w={c:merge(c2(bank,c,i,code)for i in groups(c))for c in cells}
            for name,sets in [('FC1',z),('FC2',w)]:
                stem=p+'.'+impl;d=merge(sets.values())
                record(name+'.'+stem,d);put(name,stem,d)
                for c,x in sets.items():record(name+'.'+c+'.'+impl,x)
                if p=='G':remove(name+'.'+stem,sets,[k.split('.')[-1]for k in KEYS[name]if k.startswith(stem+'.')])
    diffs=[]
    for c in ROT[:4]:
        row=[a22[c,i]['const_recovery']for i in groups(c)]
        gap=sub(row[-1],mean(row[:-1]));diffs.append(gap)
        details['S.gap.'+c]=gap
    gap=mean(diffs);point('S.diff',gap);halves('S',gap)
    point('S.B14',a22['B_rot',2]['const_recovery'])
    details['S.diff']=gap;details['S.B14']=a22['B_rot',2]['const_recovery']
    for method in ('G','P'):
        raw={(c,i):background(bank,c,i,method)for c in ROT for i in groups(c)}
        strat,levels=stack_strata(raw)
        for (c,i),r in raw.items():record('B.'+method+'.'+c+'.'+str(i),r)
        for s in STRATA:
            entry=strat[s]
            record('B.'+method+'.'+s,entry)
            if method=='G':
                put('FB',s,entry);remove('FB.'+s,levels[s],FB)
                for tag,k in [('E','E'),('RF','RF_ISO')]:halves('D.'+s+'.'+tag,entry[k])
            else:
                for metric in FB:halves('FBP.'+s+'.'+metric,entry[metric])
            subset=[r for (c,i),r in raw.items()if representative(c,i)and stratum(c,i)==s]
            record('B_rep.'+method+'.'+s,merge(subset))
    condition={'Q_rtn':agg22['Q_rtn'],'G_rtn':merge(agg22[c]for c in RTN[:2])}
    remove('FX.G_rtn',{c:agg22[c]for c in RTN[:2]},('I','G12'))
    for c in KIVI:
        e=read_fair(bank,c,'X',s='ALL')
        condition[c[0]+'_ext']=e if tech.get('external_complete')is True else {}
    for code,info in condition.items():
        put('FX',code,info);point('FX.'+code+'.D00',info.get('D00'))
        record('FX.'+code,info)
    aux['internal_matrix']=bank.core_ok
    return arrays,aux,details,drops

def run(rows,tech,*,detailed=False):
    """Pass R12 F01 post-score records, never a raw generation file."""
    bank=rows if isinstance(rows,Bank)else Bank(rows)
    fields,extra,details,drops=combine(bank,tech)
    families={f:family(f,d)for f,d in fields.items()}
    unstratified={f:family(f,d,False)for f,d in fields.items()}
    result=decide(families,extra,tech)
    result.update(families=families,unstratified=unstratified,diagnostic_points=extra,drop_model=drops,
                  inputs=bank.report(),paired_indices_sha256=DRAW_SHA)
    if detailed:
        from stats12_extra import supplement
        result['details']=supplement(bank,details,result)
    return result
def compare(primary,secondary):
    """Validate every primary by-parent vector and both interval conventions, never repair differences here."""
    peak=0.;n=0
    def check(x,y,key):
        nonlocal peak,n
        n+=1
        if x is None or y is None:need(x is y,'missing mismatch',key);return
        if isinstance(x,(bool,str,dict))or isinstance(y,(bool,str,dict)):
            need(x==y,'discrete mismatch',key,x,y);return
        if isinstance(x,(list,tuple))and any(t is None for t in x):
            need(x==y,'absent list mismatch',key);return
        a,b=np.asarray(x,float),np.asarray(y,float)
        need(a.shape==b.shape and np.isfinite(a).all()and np.isfinite(b).all(),'shape',key)
        err=float(np.max(abs(a-b)))
        need(err<=1e-8,'statistics difference',key,err);peak=max(peak,err)
    first=primary['inputs'];other=secondary['input_check']
    need(first['parents']==list(other['parents']),'parent order')
    need(first['rows']==other['executions']and first['keys']==other['keys'],'observed multiplicity')
    need(primary['paired_indices_sha256']==secondary['resampling_sha256']==DRAW_SHA,'bootstrap index identity')
    for k in ['verdict','publication_potential','technical_valid','A','R','M','B','X_rtn','X_external','triggers']:
        check(primary[k],secondary[k],k)
    for mode in ('families','unstratified'):
        for f,names in KEYS.items():
            p=primary[mode][f];q=secondary[mode][f]
            need(set(names)==set(p['rows'])==set(q['rows']),'family keys',mode,f)
            for tag in ('q','complete'):check(p[tag],q[tag],(mode,f,tag))
            for k in names:
                for col in ['value','mean','lo','hi','ordinary','dev2','dev1','active','n_nonzero','loo_min','loo_max']:
                    check(p['rows'][k][col],q['rows'][k][col],(mode,f,k,col))
    return {'max_abs':peak,'fields':n,'passed':True}
