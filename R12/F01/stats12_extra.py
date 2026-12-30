"""R12 descriptive appendix. All operations stay downstream of the frozen P0 verdict."""
from __future__ import annotations
from pathlib import Path
import csv,hashlib,json,math
import numpy as np
from stats12 import (ROT,RTN,KIVI,BASE,NUMERIC,SCHEMA,ENV,IMPL,STRATA,RG,arm,groups,representative,
                      Bank,mean,merge,sub,read_fair,background,c1,c2,stack_strata)
from stats12_gate import (N,EPS,vec,need,exact,summary,describe,preference,paths,KEYS,POPS)

def cap_partition(v0,v1,c0,c1):
    """After-treatment categories are descriptive. Every contribution has the full N denominator."""
    if any(x is None for x in (v0,v1,c0,c1)):return {}
    f=vec(v1)-vec(v0);a=vec(c0);b=vec(c1)
    need(np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all(),'invalid cut flag')
    result={'total':f}
    for i,j,label in ((1,0,'normalized'),(0,0,'never_capped'),(1,1,'persisted'),(0,1,'newly_capped')):
        z=(a==i)&(b==j)
        result[label]=z*f
        result['share_'+label]=z.astype(float)
    exact(sum(result[x]for x in ('normalized','never_capped','persisted','newly_capped')),f)
    exact(sum(v for k,v in result.items()if k.startswith('share_')),np.ones(N))
    return result

def changes(bank,left,right,metrics=('U','soft','soft1','nkl','first','second','both','cut','empty1','empty2')):
    """Right minus left, with negative KL and unmodified rate signs."""
    d={m:sub(bank.read(right,m),bank.read(left,m))for m in metrics}
    d.update({'cut_part.'+k:v for k,v in cap_partition(bank.read(left),bank.read(right),
                           bank.read(left,'cut'),bank.read(right,'cut')).items()})
    return d
def fscope(bank,c,p,i,metric,scope='GLOBAL',decoder='FIT'):
    q=read_fair(bank,c,p,i,scope,decoder,metric)
    if p=='A'and scope=='GLOBAL'and decoder=='FIT':
        for m in ['00','10','01','11']:
            a,b,d,e=(bank.read(arm(c,p,l,decoder,m,i,s=scope),metric)for l in ['11','12','21','22'])
            q['11to21_'+m]=sub(d,a);q['11to12_'+m]=sub(b,a)
            q['12to22_'+m]=sub(e,b);q['21to22_'+m]=sub(e,d)
            if all(v is not None for v in (a,b,d,e)):exact((e-b)-(e-d),q['D'+m])
        e=bank.read(arm(c,p,'22','22self','11'),metric)
        q['22self_minus_transfer']=sub(e,bank.read(arm(c,p,'22','FIT','11'),metric))
    elif p=='A22':
        for label,d,m in [('default','FIT','00'),('transfer','FIT','11'),('22self','22self','11')]:
            high=bank.read(arm(c,l='22',d=d,m=m),metric)
            for z in ('00','11'):
                for l in ('12','21'):
                    q['H_'+label+'_minus_'+l+'_'+z]=sub(high,bank.read(arm(c,p,l,'FIT',z,i),metric))
                if high is not None and q['D'+z]is not None:
                    exact(q['H_'+label+'_minus_12_'+z]-q['H_'+label+'_minus_21_'+z],q['D'+z])
    return q

def pairs(bank,c,p,i,d,m12,m21,metric='U',baseline='FIT',before='00'):
    l0,l1=[bank.read(arm(c,p,l,baseline,before,i),metric)for l in ('12','21')]
    a,b=[bank.read(arm(c,p,l,d,m,i),metric)for l,m in [('12',m12),('21',m21)]]
    r={'D00':sub(l1,l0),'D11':sub(b,a),'G12':sub(a,l0),'G21':sub(b,l1),
       'U12_00':l0,'U21_00':l1,'U12_11':a,'U21_11':b}
    r['I']=sub(r['D00'],r['D11'])
    if r['I']is not None:exact(r['I'],r['G12']-r['G21'])
    return r
def v_factor(bank,c,i,b,metric):
    y={}
    for d in ('T','H','Kfit'):
        a,z=[bank.read(arm(c,'V','21',d,m,i,b),metric)for m in ('00','01')]
        y.update({d+'_00':a,d+'_01':z,'Vgain_'+d:sub(z,a)})
    for d in ('H','Kfit'):
        y['Vgain_'+d+'_minus_T']=sub(y['Vgain_'+d],y['Vgain_T'])
    return y

def reader_means(rows):
    """Only predeclared environments; no missing group or model is silently dropped."""
    out={}
    for c in BASE:
        if any((c,i)in rows for i in groups(c)):
            out[c]=merge(rows.get((c,i),{})for i in groups(c))
    for name,models in [('G',ROT[:4]),('Q',ROT[4:]),('G_rtn',RTN[:2])]:
        if any(c in out for c in models):
            out[name]=merge(out.get(c,{})for c in models)
    if all(c in out for c in ROT[:4]):
        strata,_=stack_strata(rows)
        out['G_single']=strata['single'];out['G_shared']=strata['shared']
    return out
def model_means(rows):
    for name,models in [('G',ROT[:4]),('Q',ROT[4:]),('G_rtn',RTN[:2])]:
        if any(c in rows for c in models):yield name,merge(rows.get(c,{})for c in models)

def long_levels(bank):
    rows=[]
    for k,cols in sorted(bank.data.items()):
        r=dict(zip(SCHEMA,k))
        r['n_observed']=int(cols['present'].sum())
        for f in (*NUMERIC,'cut'):
            a=bank.read(k,f)
            if a is None:continue
            r[f]=float(a.mean());r[f+'_dev2']=float(a[:24].mean());r[f+'_dev1']=float(a[24:].mean())
            if f=='U':
                r.update(floor=int((a<=EPS).sum()),ceiling=int((a>=100-EPS).sum()),
                         nonzero=int((abs(a)>EPS).sum()))
        rows.append(r)
    return rows

def diagnostics(bank):
    cols={};pref=[]
    def add(prefix,r,decision=False):
        bucket={prefix+'.'+k:y for k,y in r.items()}
        need(not set(bucket)&set(cols),'repeated diagnostic',prefix)
        cols.update(bucket)
        if decision:pref.append(prefix)
    def batch(prefix,bycell,decision=False):
        for cell,items in (*bycell.items(),*model_means(bycell)):add(prefix+'.'+cell,items,decision)
    def grouped(prefix,bygroup,decision=False):
        for (c,i),r in bygroup.items():add(prefix+'.'+c+'.'+str(i),r,decision)
        for pop,d in reader_means(bygroup).items():add(prefix+'.'+pop,d,decision)
    for metric in ['U','nkl','soft']:
        decisions=metric=='U'
        for scope in ('GLOBAL','ALL'):
            batch('factor.'+metric+'.'+scope,
                 {c:fscope(bank,c,'A','-',metric,scope)for c in BASE},decisions)
        batch('factor.'+metric+'.FIX',{c:fscope(bank,c,'A','-',metric,decoder='FIX')for c in ROT},decisions)
        for c in KIVI:
            r=read_fair(bank,c,'X',s='ALL',field=metric)
            add('external.'+metric+'.'+c,r,decisions)
        for d,m,models in [('soloK','10',BASE),('soloV','01',BASE),('stress','11',BASE),
                           ('IP','10',ROT),('CONST12','10',ROT),('IPboth','11',('B_rot','Q_rot')),
                           ('NORM','11',('B_rot','Q_rot')),('C','10',RTN)]:
            rows={c:pairs(bank,c,'A','-',d,m,m,metric,baseline='ZERO'if d=='C'else'FIT')for c in models}
            if d in ('IPboth','NORM'):
                for c,r in rows.items():add('alternative.'+metric+'.'+d+'.'+c,r,decisions)
            else:batch('alternative.'+metric+'.'+d,rows,decisions)
        grouped('A22factor.'+metric,{(c,i):fscope(bank,c,'A22',i,metric)for c in BASE for i in groups(c)},decisions)
        grouped('A22target.'+metric,{(c,i):pairs(bank,c,'A22',i,'target','10','01',metric)
                                     for c in BASE for i in groups(c)},decisions)
        grouped('A22C.'+metric,{(c,i):pairs(bank,c,'A22',i,'C','10','10',metric,'ZERO')
                                for c in RTN for i in groups(c)},decisions)
        for d in ('CONST1','ORACLE'):
            units={}
            for c in ROT:
                for i in groups(c):
                    low=bank.read(arm(c,'A22','12',i=i),metric)
                    high=bank.read(arm(c,'A22','21',i=i),metric)
                    read=bank.read(arm(c,'A22','12',d,'10',i),metric)
                    units[c,i]={'D00':sub(high,low),'D11':sub(high,read),'G12':sub(read,low),'I':sub(read,low)}
            grouped('A22.'+metric+'.'+d,units,decisions)
        if metric!='soft':
            for code,impl in [('res','residual'),('shift','shift')]:
                batch('C1.'+metric+'.'+impl,{c:c1(bank,c,code,metric)for c in ROT})
                grouped('C2.'+metric+'.'+impl,{(c,i):c2(bank,c,i,code,metric)for c in ROT for i in groups(c)})
            for b in ('RAW','CLEAN'):
                groups_by_class={k:[]for k in STRATA}
                for c in ('B_rot','E_rot','Q_rot'):
                    for i in RG[c[0]]:
                        r=v_factor(bank,c,i,b,metric)
                        add('V.'+metric+'.'+b+'.'+c+'.'+str(i),r)
                        key='Q'if c=='Q_rot'else'shared'if i==RG[c[0]][1]else'single'
                        groups_by_class[key].append(r)
                for key,v in groups_by_class.items():add('V.'+metric+'.'+b+'.'+key,merge(v))
    for label,layout in [('12','12'),('21','21')]:
        for d,m,cells in [('FIT','11',BASE),('C','10',RTN)]:
            baseline='FIT' if d=='FIT'else'ZERO'
            batch('endpoints.'+label+'.'+d,{c:changes(bank,arm(c,l=layout,d=baseline),arm(c,l=layout,d=d,m=m))for c in cells})
            grouped('endpoints.A22.'+label+'.'+d,{(c,i):changes(bank,arm(c,'A22',layout,baseline,'00',i),
                           arm(c,'A22',layout,d,m,i))for c in cells for i in groups(c)})
    for c in KIVI:
        for l in ('24','42'):
            add('endpoints.'+l+'.'+c,changes(bank,arm(c,'X',l,s='ALL'),arm(c,'X',l,m='11',s='ALL')))
    for c in ROT:
        for i in groups(c):
            key=arm(c,'A22','12','CONST1','10',i);other=arm(c,'A22','12','ORACLE','10',i)
            for code in ('res','shift'):
                b=arm(c,'C2','12','CONST1','-',i,a='BL',h=code)
                add('BL_ORACLE.'+c+'.'+str(i)+'.'+code,changes(bank,other,b,metrics=('U','nkl')))
    for c in ('B_rot','E_rot','Q_rot'):
        for i in RG[c[0]]:
            for n in ('L','G','T'):
                cols[f'P1ref.{c}.{i}.{n}.nkl']=bank.read(arm(c,'B','12',n,'-',i,'ISO'),'nkl')
    return cols,pref

def described(cols):
    # Identical numerical vectors share one CPU bootstrap operation only.
    unique={};tokens={}
    for key,x in cols.items():
        if x is None:
            token='missing'
        else:
            token=hashlib.sha256(vec(x).astype('<f8').tobytes()).hexdigest()
            if token in unique:need(np.array_equal(unique[token],x),'vector digest collision')
        unique[token]=x;tokens[key]=token
    d=describe(unique)
    return {k:d[t]for k,t in tokens.items()}
def supplemental_preference(x,y):
    def arm_ci(r):
        ci=r.get('ordinary')or[None,None]
        return dict(lo=ci[0],hi=ci[1],active=r.get('active',False))
    d=preference(arm_ci(y),arm_ci(x))
    d.update(D00=x['mean'],D11=y['mean'],raw_ci=x['ordinary'],fair_ci=y['ordinary'],
             point_abs_shrunk=abs(y['mean'])<abs(x['mean']) if None not in (x['mean'],y['mean'])else None)
    return d

def supplement(bank,main,result):
    optional,pref=diagnostics(bank)
    need(not set(main)&set(optional),'duplicate supplemental IDs')
    out=described({**main,**optional})
    assessments=[]
    for name in pref:
        z=supplemental_preference(out[name+'.D00'],out[name+'.D11'])
        label='descriptive_ordinary'
        if name in ('factor.U.GLOBAL.G','factor.U.GLOBAL.Q'):
            p=name.split('.')[-1]
            hard=result['families']['FA']['rows']
            z.update(result['preference'][p])
            z.update(raw_ci=[hard[p+'.D00'][k]for k in ['lo','hi']],fair_ci=[hard[p+'.D11'][k]for k in ['lo','hi']])
            label='FA_simultaneous'
        assessments.append(dict(key=name,scope=label,**z))
    checkB=[]
    for method in ('G','P'):
        for group in STRATA:
            prefix='B_rep.'+method+'.'+group+'.'
            for env in ENV:
                r=out[prefix+'RF_'+env];s=out[prefix+'U_'+env]
                a,b=r['mean'],s['mean']
                checkB.append(dict(method=method,stratum=group,env=env,reference='F',metric='RF vs U recovery',
                        risk=a,recovery=b,ordinary_RF=r['ordinary'],ordinary_U=s['ordinary'],
                        opposite=None if None in (a,b)else bool((a>0>b)or(a<0<b)),
                        RF_dev2=r['dev2'],RF_dev1=r['dev1'],U_dev2=s['dev2'],U_dev1=s['dev1']))
    return dict(contrasts=out,levels=long_levels(bank),preference=assessments,B_representative=checkB,
                supplemental_closure=bank.failures,descriptive_only=True,
                negative_KL='nkl is negative full-vocabulary KL. B.RF and B.RT are KL improvements.',
                external_labels='external G12=G24, G21=G42. Separate 2-bit contrasts.',
                rates='cut/both/empty shares in 0..1. Scores in 0..100. Split is DEV2 then DEV1.')
def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def packed(x):return json.dumps(x,default=clean,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def emit(folder,name,rows):
    seq=list(rows)
    if not seq:return
    fields=list(dict.fromkeys(k for r in seq for k in r))
    with (folder/name).open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in seq:w.writerow({k:packed(v)if isinstance(v,(list,tuple,dict,np.ndarray))else v for k,v in row.items()})
def save_contrasts(root,table,stem='descriptive'):
    import gzip,io
    emit(root,stem+'.csv',({'key':k,**{z:x for z,x in s.items()if z!='value'}}for k,s in table.items()))
    with (root/(stem+'_parents.csv.gz')).open('xb')as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=5)as stream:
            with io.TextIOWrapper(stream,encoding='utf-8',newline='')as file:
                w=csv.writer(file)
                w.writerow(['key']+['j%d'%i for i in range(N)])
                for k,row in table.items():w.writerow([k]+(row.get('value')or [None]*N))
def write(primary,dest):
    """One isolated output subfolder. No overwrite or modification of the scoring input."""
    root=Path(dest);root.mkdir(parents=True,exist_ok=False)
    details=primary.get('details')
    main={k:q for k,q in primary.items()if k!='details'}
    (root/'primary.json').write_text(packed(main)+'\n',encoding='utf8')
    emit(root,'thresholds.csv',main['thresholds'])
    emit(root,'precision.csv',({'key':k,**r}for k,r in main['sample_size'].items()))
    emit(root,'leave_model.csv',({'key':k,**(r or{})}for k,r in main['drop_model'].items()))
    emit(root,'family.csv',(dict(mode=mode,family=f,key=key,q=x['q'],complete=x['complete'],**r)
              for mode in ('families','unstratified')for f,x in main[mode].items()for key,r in x['rows'].items()))
    if details is not None:
        save_contrasts(root,details['contrasts'])
        for key in ['levels','preference','B_representative']:emit(root,key+'.csv',details[key])
        (root/'scope.json').write_text(packed({k:x for k,x in details.items()if k not in
                    ('contrasts','levels','preference','B_representative')})+'\n',encoding='utf8')
    return root
