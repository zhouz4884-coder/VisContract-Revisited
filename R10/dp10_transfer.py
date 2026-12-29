"""R10 B2. Offline paired transfer, deployment controls, and gate components.

No label or model access. The caller supplies already scored DEV arrays keyed
by (physical layout digest, deployed rule).
"""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import dp10 as d
import dp10_score as b3


def _normalize(raw):
    if len(raw)!=48:raise ValueError(('need 48 parents',len(raw)))
    data=np.array([[float(p['U']),float(p['first']),float(p['second']),
                    float(p['both']),float(np.mean(np.asarray(p['kl'],dtype=float))),
                    d._integer(p['bytes'])] for p in raw],dtype=np.float64)
    if not np.isfinite(data).all() or np.min(data[:,:3])<0 or np.max(data[:,:3])>100+1.e-7:
        raise ValueError('U, first and second must be finite in [0,100]')
    if not set(data[:,3]).issubset({0.,1.,100.}):raise ValueError('both must indicate two perfect answers')
    data[:,3]=100.*(data[:,3]>0)
    if data[:,4].min() < -1.e-7 or data[:,5].min()<=0:
        raise ValueError('invalid forward KL or archive size')
    if not np.allclose(data[:,0],np.minimum(data[:,1],data[:,2]),atol=1.e-6,rtol=0):
        if data[:,1:3].max()<=1 and np.allclose(data[:,0],100.*np.minimum(data[:,1],data[:,2]),atol=1e-6,rtol=0):
            data[:,1:3]*=100.
        else:raise ValueError('U differs from min(first, second) after scale conversion')
    if not np.array_equal(data[:,0]>=100.-1.e-9,data[:,3]>0):
        raise ValueError('both != (U == 100)')
    return data


def _id(e):
    if not isinstance(e,dict):return str(e)
    for key in ('src','sha','source','parent','qid','id'):
        if key in e:return str(e[key])
    return d.sha(d.canonical(e))


def collect(folder,X,group=None):
    rows=b3._allow()
    f=d.load(folder);m=f['meta']
    if isinstance(group,(list,tuple,np.ndarray)) and len(group)==48:
        if list(group)!=[x['group'] for x in rows]:raise ValueError('DEV order mismatch')
        group='DEV'
    lo,hi=m['rules']
    names={'BF16':('BF16','BF16')};payment=None;arms={}
    for z in f['deploy_all']:
        if z['name'].startswith('B3_'):continue
        name=z['name']+'/'+z['rule']
        key=(z['sha'],z['rule'])
        if name in names and names[name]!=key:raise ValueError('ambiguous arm')
        names[name]=key
    # NORM/other A controls only if supplied. Do not require optional evaluation.
    for origin in ('J','F'):
        if origin not in f['layouts']:continue
        k=d.h(f['layouts'][origin])
        for rule in ('NORM','IP12','LAMBDA'):
            if (k,rule) in X:names[origin+'/'+rule]=(k,rule)
    for key in sorted(set(names.values())):
        if key not in X:raise KeyError(('missing mandatory B2 output',key))
        values=_normalize(X[key])
        if key!=('BF16','BF16'):
            if payment is None:payment=values[:,5].copy()
            if not np.array_equal(values[:,5],payment):
                raise ValueError(('unequal bytes within checkpoint/codec/rate',key))
        arms[key]=values
    arr={name:arms[key] for name,key in names.items()}
    pairs={}
    def add(k,a,b):
        if k in pairs:raise ValueError(('duplicate contrast',k))
        if a not in arr or b not in arr:raise KeyError((k,a,b))
        pairs[k]=(a,b)
        if names[a]==names[b] and not np.array_equal(arr[a],arr[b]):
            raise ValueError('same layout/policy has nonidentical scores')
    # Positive = first named arm minus second named arm. Subtraction is per parent.
    for family in ('CF','CC','POOL'):
        a=family+'_'+lo
        b=family+'_'+hi
        if a+'/'+lo not in arr and b+'/'+hi not in arr:continue
        A,B,C,D=(a+'/'+lo,a+'/'+hi,b+'/'+lo,b+'/'+hi)
        add(family+'_L',D,B)
        add(family+'_G',B,A)
        add(family+'_total',D,A)
        add(family+'_reverse',A,C)
        if not np.allclose(arr[D]-arr[A],(arr[B]-arr[A])+(arr[D]-arr[B]),atol=1e-9,rtol=0):
            raise ArithmeticError('G + L mismatch')
    best='CF_'+hi+'/'+hi
    if best in arr:
        for k in ('J','F','CF_CONST12','CC_'+hi,'POOL_'+hi,'K2V1','K1V2','spread','Q_swap'):
            if k+'/'+hi in arr:add('CF_right_vs_'+k,best,k+'/'+hi)
        if 'CF_CONST12/CONST12' in arr:
            add('CF_const_transfer','CF_CONST12/CONST12','CF_LS/CONST12')
            add('CF_const_deploy_IP','CF_CONST12/IP','CF_LS/IP')
            add('CF_const_vs_LS','CF_LS/CONST12','CF_LS/LS')
            add('CF_IP_vs_const','CF_IP/IP','CF_IP/CONST12')
    for g in (lo,hi):
        if 'F/'+g in arr:add('F_minus_J_'+g,'F/'+g,'J/'+g)
        if 'Q_swap/'+g in arr:add('Qswap_minus_CF_LS_'+g,'Q_swap/'+g,'CF_LS/'+g)
    if m['codec']=='rot' and m['tag']!='Q' and m['rate']==1.25:
        for j in range(12):add('CF_L_omit_'+str(j).zfill(2),
             f'CF_IP_loo{j:02d}/IP',f'CF_LS_loo{j:02d}/IP')
    if not pairs:raise ValueError('no B2 comparisons')
    order=[_id(q) for q in f['cal_ids']]
    if len(order)!=12 or len(set(order))!=12:raise ValueError('inconsistent CAL identifiers')
    return dict(tag=m['tag'],codec=m['codec'],rate=m['rate'],cap=m['cap'],rules=m['rules'],
          protocol=f['protocol'],local_sha=f['local_sha'],pool_sha=d.sha(d._read(d._safe_dir(folder)/'pool.lock.json')),
          cal_ids=order,group=str(group),names=names,pairs=pairs,values=arr,
          parents=[r['parent'] for r in rows],
          observed_hash=d.sha(d.canonical({name:v.tolist() for name,v in arr.items()})))


def _record(tag,codec,rate,group):
    return dict(tag=tag,codec=codec,rate=rate,group=group)


def _delta(c,k):
    a,b=c['pairs'][k]
    return c['values'][a]-c['values'][b]


def _meanvec(x):
    v=x.mean(0)
    return dict(U=float(v[0]),first=float(v[1]),second=float(v[2]),both=float(v[3]),
                kl=float(v[4]),bytes_mean=float(v[5]),bytes_min=float(x[:,5].min()),bytes_max=float(x[:,5].max()))


def _interval_many(x,W):
    """Rows are fixed contrast vectors across the same parent order."""
    out=[]
    for start in range(0,len(x),16):
        block=np.asarray(x[start:start+16],float)
        vals=W@block.T
        bounds=np.quantile(vals,[.025,.975,.025/4,1.-.025/4],axis=0)
        for lower,upper,adjlo,adjhi in bounds.T:
            out.append(dict(lo95=float(lower),hi95=float(upper),lo_adj=float(adjlo),hi_adj=float(adjhi)))
    return out


def _report(cells,tag,codec,rate,group,W,arrays):
    # All selected checkpoints contribute at every parent. Optional separate
    # controls which are missing in any member are not pooled.
    ids=cells[0]['parents'][b3._slice(group)];n=len(ids)
    take=b3._slice(group)
    spec=_record(tag,codec,rate,group)
    if tag=='Gemma4models':
        if len({tuple(c['cal_ids']) for c in cells})!=1:
            raise ValueError('CAL order inconsistent across models')
    tests=sorted(set.intersection(*(set(c['pairs'])for c in cells)))
    arm_names=sorted(set.intersection(*(set(c['names'])for c in cells)))
    for name in arm_names:
        if '_loo' in name:continue
        values=np.mean([c['values'][name][take] for c in cells],axis=0)
        arrays['levels'].append(dict(**spec,arm=name,n=n,**_meanvec(values)))
    vectors=[]
    for test in tests:
        sub=np.stack([_delta(c,test)[take] for c in cells])
        v=sub.mean(0);vectors.append(v[:,0])
        A,B=cells[0]['pairs'][test]
        same=sum(c['names'][A][0]==c['names'][B][0] for c in cells)
        same_rule=sum(c['names'][A]==c['names'][B] for c in cells)
        g=dict(**spec,contrast=test,arm_plus=A,arm_minus=B)
        # mean bytes delta is always zero for the same-cost transfer contrasts.
        if (v[:,5]!=0).any():raise ValueError(('nonzero byte delta',g))
        arrays['summary'].append(dict(**g,n=n,models=len(cells),same_layout=same,
              identical_execution=same_rule,**_meanvec(v),**b3._discrete_counts(v[:,0])))
        if group=='DEV':
            for j,parent in enumerate(ids):
                arrays['parents'].append(dict(**g,parent=parent,U=float(v[j,0]),first=float(v[j,1]),
                         second=float(v[j,2]),both=float(v[j,3]),kl=float(v[j,4]),
                         U_KL_discordant=bool(v[j,0]*v[j,4]>0)))
        for parent,u in zip(ids,(v[:,0].sum()-v[:,0])/(n-1)):
            arrays['drop_parent'].append(dict(**spec,contrast=test,parent=parent,U=float(u)))
        if len(cells)>1:
            for i,c in enumerate(cells):
                avg=np.delete(sub,i,axis=0).mean((0,1))
                arrays['drop_model'].append(dict(**spec,contrast=test,excluded=c['tag'],U=float(avg[0]),kl=float(avg[4])))
    for row,bounds in zip(arrays['summary'][-len(tests):],_interval_many(vectors,W)):
        row.update(bounds)


def _gate(arrays):
    records=arrays['summary']
    def get(tag,codec,rate,contrast='CF_L',group='DEV'):
        return next((r for r in records if (r['tag'],r['codec'],r['rate'],r['contrast'],r['group'])==
                         (tag,codec,rate,contrast,group)),None)
    def primary(contrast='CF_L',group='DEV'):
        return get('Gemma4models','rot',1.25,contrast,group)
    def score(row):return None if row is None else row['U']
    def positive(row):return None if row is None else row['U']>0
    def any_positive(rows):
        if any(positive(x) is True for x in rows):return True
        return False if all(x is not None for x in rows) else None
    def all_positive(values,n):
        return all(v>0 for v in values) if len(values)==n else None
    L=primary()
    CC=primary('CC_L')
    search=primary('POOL_L')
    DEV1=primary(group='DEV1');DEV2=primary(group='DEV2')
    delete={r['excluded']:r['U'] for r in arrays['drop_model']
            if r['tag']=='Gemma4models' and r['codec']=='rot' and r['group']=='DEV' and
               r['rate']==1.25 and r['contrast']=='CF_L'}
    folds=[score(primary(f'CF_L_omit_{j:02d}')) for j in range(12)]
    n_positive=sum(v is not None and v>0 for v in folds) if all(v is not None for v in folds) else None
    qwen=get('Q','rot',1.25)
    rtn=[get(tag,'rtn',1.50) for tag in ('B','M')]
    outer=[qwen]+rtn
    conditions={
        'L_at_least_2':None if L is None else L['U']>=2,
        'L_adjusted_lower_positive':None if L is None else L['lo_adj']>0,
        'DEV2_positive':positive(DEV2),'DEV1_positive':positive(DEV1),
        'drop_each_model_positive':all_positive(list(delete.values()),4),
        'common_CAL_deletion_at_least_10_positive':None if n_positive is None else n_positive>=10,
        'CC_or_pool_positive':any_positive([CC,search]),
        'Q125_or_one_RTN150_positive':any_positive(outer)}
    def compact(q):
        if q is None:return None
        return {k:q[k] for k in ('U','lo95','hi95','lo_adj','hi_adj','same_layout','models','n','win','loss','tie')}
    return dict(primary=compact(L),G=compact(primary('CF_G')),total=compact(primary('CF_total')),
        dev1=compact(DEV1),dev2=compact(DEV2),cc=compact(CC),pool=compact(search),
        qwen=compact(qwen),rtn_B=compact(rtn[0]),rtn_M=compact(rtn[1]),leave_model=delete,
        common_CAL_omit=folds,common_CAL_positive=n_positive,
        primary_controls=conditions,
        controls_pass=None if any(v is None for v in conditions.values()) else all(conditions.values()),
        primary_upper_below_2=None if L is None else L['hi_adj']<2.,
        outer_coverage_complete=all(x is not None for x in outer),
        scope='B2 transfer components only. Matrix coverage, P_U, A, evidence quality and final verdict are separate.')


def aggregate(collected,dest):
    """Returns {'summary': rows, 'gate': components}, plus append-only CSVs.

    No partial population may be called a four-model mean.
    """
    cal=list(collected)
    if not cal:raise ValueError('empty list of B2 conditions')
    parents=[p['parent'] for p in b3._allow()]
    parts={}
    for c in cal:
        if c['parents']!=parents:raise ValueError('inconsistent DEV parents or order')
        k=c['tag'],c['codec'],c['rate']
        if k in parts:raise ValueError(('duplicate condition',k))
        parts[k]=c
    weights={n:b3._weights(n)[n+1:] for n in (24,48)}
    arrays={k:[] for k in ('summary','levels','parents','drop_parent','drop_model','aliases')}
    for (tag,codec,rate),c in parts.items():
        for name,(sha,rule) in c['names'].items():
            arrays['aliases'].append(dict(tag=tag,codec=codec,rate=rate,name=name,sha=sha,rule=rule))
        for group in b3.GROUPS:
            _report([c],tag,codec,rate,group,weights[len(parents[b3._slice(group)])],arrays)
    for rate in (1.25,1.5):
        if all((k,'rot',rate) in parts for k in b3.CHECKPOINTS):
            groupdata=[parts[(k,'rot',rate)]for k in b3.CHECKPOINTS]
            for group in b3.GROUPS:
                _report(groupdata,'Gemma4models','rot',rate,group,weights[len(parents[b3._slice(group)])],arrays)
    gate=_gate(arrays)
    root=d._safe_dir(dest,True)
    artifacts={}
    for name,records in arrays.items():
        if not records:continue
        path=root/('b2_'+name+'.csv')
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader();writer.writerows(records)
        artifacts[name]=dict(n=len(records),sha=d.sha(d._read(path)))
    lock=dict(seed=b3.SEED,replicates=b3.DRAWS,script=d.sha(d._read(d.ROOT/'dp10_transfer.py')),
           stats=d.sha(d._read(d.ROOT/'dp10_score.py')),allow=d.sha(d._read(d.ROOT/'allow10.json')),
           inputs=[{k:v for k,v in c.items() if k in ('tag','codec','rate','cap','observed_hash',
                   'pool_sha','local_sha','protocol','cal_ids')}for c in cal],files=artifacts)
    d._write(root/'b2_gate.json',gate)
    d._write(root/'b2_audit.json',lock)
    note="""# B2 转移损失统计口径

仅旧 DEV。每一行按 arm_plus 减 arm_minus，U 越高越好，KL 越低越好。first、second、both 用百分制，both 指两问都拿满分。same_layout 是相同位宽布局的检查点数，identical_execution 再要求读法相同。相同执行的零差不删除。

- 主行在 b2_summary.csv 取 Gemma4models、rot、1.25、DEV、CF_L。L 为 CF_IP 与 CF_LS 都按 IP 部署的 U 差。G 为 CF_LS 固定位宽只换读法。每页核验 L+G 等于总差。reverse 固定左列部署，左列选择减右列选择。CC、POOL 分别为压缩背景和同一整页池。
- b2_levels.csv 报各分支绝对值。b2_parents.csv 保留逐父文档差，包括 U 与 KL 方向不一致的项目。b2_aliases.csv 对照完整布局摘要和增益。b2_drop_parent.csv 与 b2_drop_model.csv 保持原选择，重算删页和去单模型结果。CF_L_omit_00 等为共同删 CAL 一页后重新选择的固定部署。
- 仅四个 Gemma 旋转码齐备才按模型等权合成。按父文档配对有放回重抽 50,000 次，种子 6122811。普通 95% 与两端 0.025/4 的区间均针对 U 差，其他指标为描述统计。DEV2、DEV1 及合并 DEV 独立展示。
- b2_gate.json 仅拆分 B2 相关条件。外推检查在 Qwen 1.25 或 B/M 任一 RTN 1.50 里有正向结果，另列三项齐备性。缺项记 null；任一门槛都不能替代技术闭合、前置锁、P_U 或最终综合判决。
"""
    with (root/'b2_notes.md').open('x',encoding='utf8')as f:f.write(note)
    return dict(summary=arrays['summary'],gate=gate)

