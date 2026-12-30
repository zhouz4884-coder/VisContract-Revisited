"""Predeclared R12 P1. Reads already-scored rows only; never revises the P0 decision."""
from __future__ import annotations
from pathlib import Path
from itertools import product
import numpy as np
from stats12 import SCHEMA,RG,IMPL,N,arm,paths,sub,merge,stratum,Bank,mean,exact,need
from stats12_extra import described,save_contrasts,emit,packed
from stats12_gate import STRATA

READERS=(14,19,24,29,34)
D_ARM=('LL','LG','GL','GG','pL','pG','oL','oG','F')
S_IMPL=('switch','copy')
MASKS=tuple(format(i,'05b') for i in range(32))
REP=tuple((m+'_rot',i)for m,indices in RG.items()for i in indices)
def dkey(c,i,q):return arm(c,'D','12','direction','-',i,'ISO',q,'project')
def skey(h,m):return arm('B_rot','S','12','subset',m,'2','RAW','-',h)
def keys(triggers):
    if triggers['D']:
        for (c,i),q in product(REP,D_ARM):yield dkey(c,i,q)
    if triggers['S']:
        for h,m in product(S_IMPL,MASKS):yield skey(h,m)
def get_table(rows,primary):
    want=set(keys(primary['triggers']));data={};ex=set()
    parents=primary['inputs']['parents']
    for r in rows:
        k=tuple(r[f]for f in SCHEMA)
        need(k in want,'untriggered or extra P1 key',k)
        j=int(r['j'])
        need(r['run']=='F01'and 0<=j<N and parents[j]==r['anonymous_parent']and
             r['split']==('DEV2'if j<24 else'DEV1'),'P1 identity',k,j)
        need(r['execution_id']and r['execution_id']not in ex,'P1 repeated execution',k,j)
        ex.add(r['execution_id'])
        x=data.setdefault(k,np.full((2,N),np.nan))
        need(np.isnan(x[0,j]),'duplicate P1 arm',k,j)
        x[:,j]=float(r['U']),-float(r['KL'])
        need(0<=x[0,j]<=100 and np.isfinite(x[:,j]).all(),'invalid P1 metrics',k,j)
    need(set(data)==want,'incomplete P1',len(want-set(data)))
    for k,v in data.items():need(np.isfinite(v).all(),'partial P1',k)
    return data
def additions(rows,flag):
    names=('KL_full_add','KL_add_full','gap_max','gap_rms')
    table={}
    for r in rows:
        h=r['impl'];j=int(r['j'])
        need(flag and h in S_IMPL and 0<=j<N,'unrequested z_add',h,j)
        for f in names:
            z=table.setdefault('S.'+h+'.logit.'+f,np.full(N,np.nan))
            need(np.isnan(z[j]),'duplicate z_add',h,j)
            z[j]=float(r[f])
            if f.startswith('gap'):need(z[j]>=0,'negative centered norm',h,j)
        need(float(r['gap_max'])+1e-10>=float(r['gap_rms']),'gap RMS greater than maximum',h,j)
    if flag:need(len(table)==8 and all(np.isfinite(v).all()for v in table.values()),'missing paired z_add')
    return table
def d_effects(d):
    z=paths(d)
    return dict(**d,parallel_L=z['a_first'],parallel_G=z['a_last'],orthogonal_L=z['m_first'],
                orthogonal_G=z['m_last'],parallel=z['a'],orthogonal=z['m'],interaction=z['j'],
                gain=z['gain'],parallel_minus_orthogonal=z['a']-z['m'],
                pL_vs_F=d['pL']-d['F'],pG_vs_F=d['pG']-d['F'],oL_vs_F=d['oL']-d['F'],oG_vs_F=d['oG']-d['F'],
                pL_vs_oL=d['pL']-d['oL'],pG_vs_oG=d['pG']-d['oG'],
                pG_vs_pL=d['pG']-d['pL'],oG_vs_oL=d['oG']-d['oL'])
def s_effects(d):
    out={'arm.'+k:v for k,v in d.items()}
    low=d['00000'];high=d['11111'];sums=[]
    for j,r in enumerate(READERS):
        bit=1<<(4-j)
        solo=d[format(bit,'05b')]-low;drop=high-d[format(31-bit,'05b')]
        sums.append(solo)
        out['only_gain.'+str(r)]=solo;out['remove_loss.'+str(r)]=drop
        out['remove_gain.'+str(r)]=-drop
    out['all_gain']=high-low;out['sum_individual']=sum(sums)
    out['J']=out['all_gain']-out['sum_individual']
    return out
def reason(primary,name):
    tests=[x for x in primary['thresholds']if x['key'].startswith(name+'.')]
    return dict(triggered=primary['triggers'][name],checks=tests,
                skipped=None if primary['triggers'][name]else 'prespecified trigger not met',
                failed_inputs=[x['key']for x in tests if not x['passed']])
def run(rows,z_add,primary,p0_rows=None):
    """Optional p0_rows validates each native U and -KL endpoint against the original long table."""
    trigger=primary['triggers'];points=get_table(rows,primary)
    output=additions(z_add,trigger['S'])
    b=None
    if p0_rows is not None and points:
        b=p0_rows if isinstance(p0_rows,Bank)else Bank(p0_rows)
        need(b.parents==primary['inputs']['parents'],'P0 parent order')
    res=dict(used_for_verdict=False,verdict=primary['verdict'],D=reason(primary,'D'),S=reason(primary,'S'),
             rows=len(points)*N,closure=[],ranges=[],scope='diagnostic only, original P0 verdict retained',
             native_caveat='Scored U and KL are endpoint readbacks only. Validate token/stopping/logit equality separately.')
    def verify(tag,z,ref,f):
        need(ref is not None,'missing P0 reference',tag)
        gap=float(np.max(abs(z-np.asarray(ref))))
        tol=1e-8 if f=='nkl'else 1e-10
        res['closure'].append(dict(key=tag,max_abs=gap,metric=f,tolerance=tol,passed=gap<=tol))
    def add(stem,values):
        for k,v in values.items():output[stem+'.'+k]=v
    def cached(prefix):
        return primary.get('details',{}).get('contrasts',{}).get(prefix,{}).get('value')
    for ix,field in enumerate(('U','nkl')):
        if trigger['D']:
            bins={s:[]for s in STRATA}
            for c,i in REP:
                d={q:points[dkey(c,i,q)][ix]for q in D_ARM}
                for q,n in [('LL','L'),('GG','G'),('F','T')]:
                    if b:
                        ref=b.read(arm(c,'B','12',n,'-',i,'ISO'),field)
                    elif field=='U':ref=cached(f'B.G.{c}.{i}.U_{n}_ISO')
                    else:
                        ref=cached(f'P1ref.{c}.{i}.{n}.nkl')
                        if ref is None:continue
                    verify(f'D.{c}.{i}.{q}',d[q],ref,field)
                v=d_effects(d)
                bins[stratum(c,i)].append(v)
                add(f'D.{field}.{c}.{i}',v)
            for key,rows0 in bins.items():add('D.'+field+'.'+key,merge(rows0))
        if trigger['S']:
            for h in S_IMPL:
                z={m:points[skey(h,m)][ix]for m in MASKS}
                for m,n in [('00000','LL'),('11111','GG')]:
                    for impl,name in [('res','residual'),('shift','shift')]:
                        ref=b.read(arm('B_rot','C2','12','CONST1','-',2,a=n,h=impl),field)if b else cached(
                            f'C2.{field}.{name}.B_rot.2.{n}')
                        verify('S.'+h+'.'+n+'.'+impl,z[m],ref,field)
                prefix='S.'+h+'.'+field
                add(prefix,s_effects(z))
                for r in range(6):
                    masks=[m for m in MASKS if m.count('1')==r]
                    means=np.array([z[m].mean()for m in masks])
                    output[prefix+'.size_mean.'+str(r)]=mean(z[m]for m in masks)
                    res['ranges'].append(dict(impl=h,metric=field,subset_size=r,n_subsets=len(masks),
                         mean=float(means.mean()),min_of_means=float(means.min()),max_of_means=float(means.max()),
                         min_masks=[m for m,y in zip(masks,means)if abs(y-means.min())<=1e-10],
                         max_masks=[m for m,y in zip(masks,means)if abs(y-means.max())<=1e-10]))
    res['contrasts']=described(output)
    res['scored_endpoints_ok']=all(r['passed']for r in res['closure'])
    res['scored_endpoints_complete']=len(res['closure'])==int(trigger['D'])*36+int(trigger['S'])*16
    return res
def write(result,dest):
    root=Path(dest);root.mkdir(parents=True,exist_ok=False)
    (root/'p1.json').write_text(packed({k:v for k,v in result.items()if k!='contrasts'})+'\n',encoding='utf8')
    for name in ('closure','ranges'):emit(root,name+'.csv',result[name])
    if result['contrasts']:save_contrasts(root,result['contrasts'],'p1')
    return root
