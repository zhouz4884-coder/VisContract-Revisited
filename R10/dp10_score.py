"""R10 B3 offline paired scoring; inputs are already-scored arrays, never labels.

Call collect(folder, U, group), then aggregate([collected,...], dest).
The bootstrap resamples parents only and recomputes all action-pair signs.
"""
from pathlib import Path
import csv
import json
import hashlib
import math
import numpy as np
import dp10 as d

METRICS=('alpha','mse','mass','out','kl','k1')
DRAWS=50000
SEED=6122811
AXES=('left','right','interaction')
CHECKPOINTS=('B','E','N','M')
GROUPS=('DEV','DEV2','DEV1')


def _allow():
    d._safe_dir(d.ROOT)
    x=json.loads(d._read(d.ROOT/'allow10.json'))
    rows=x['dev']
    if len(rows)!=48 or [r['group'] for r in rows]!=['DEV2']*24+['DEV1']*24:
        raise ValueError('expected 48 parents in DEV2, DEV1 order')
    parents=[r['parent'] for r in rows]
    if len(set(parents))!=48 or set(parents)&{r['parent'] for r in x['cal']}:
        raise ValueError('non-independent parent identities')
    return rows


def collect(folder,U,group=None):
    """Freeze each pair's [rule, endpoint, parent] U array after checking both locks."""
    rows=_allow()
    f=d.load(folder);m=f['meta'];rules=m['rules']
    if isinstance(group,(tuple,list,np.ndarray)) and len(group)==48:
        if list(group)!=[r['group'] for r in rows]:raise ValueError('DEV order mismatch')
        group='DEV'
    pairrows=[]
    for pair in f['pairs']:
        if pair['old_pair'] or d.pair_id(pair['a'],pair['b'])!=pair['id']:raise ValueError('ineligible pair')
        block=np.asarray([[U[(pair[k],g)]for k in ('a','b')] for g in rules],dtype=np.float64)
        if block.shape!=(2,2,48) or not np.isfinite(block).all() or block.min()<-1e-8 or block.max()>100+1e-8:
            raise ValueError('expected one U score between 0 and 100 for each DEV parent')
        pred=f['predictions'][pair['id']]
        assert set(pred)==set(METRICS)
        for name,v in pred.items():
            for g in rules:
                assert v[g]['choice'] in (pair['a'],pair['b'])
        pairrows.append(dict(pair=pair,pred=pred,U=block.tolist()))
    p=d._safe_dir(folder)
    return dict(tag=m['tag'],codec=m['codec'],rate=m['rate'],cap=m['cap'],rules=rules,
                external_group=str(group),parents=[r['parent'] for r in rows],pairrows=pairrows,
                local_sha=f['local_sha'],protocol=f['protocol'],pool_sha=d.sha(d._read(p/'pool.lock.json')))


def signs(x):
    a=np.asarray(x,dtype=np.float64)
    return np.where(abs(a)<=d.EPS,0,np.sign(a))


def score(v,p):
    return .5*(1+signs(v)*signs(p))


def _midrank(x):
    """Centered midranks (ties get their exact average rank)."""
    a=np.where(abs(x)<=d.EPS,0.,x)
    v=np.sign(a[...,None]-a[...,None,:]).sum(-1)
    norm=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.divide(v,norm,out=np.full_like(v,np.nan),where=norm>0)


def _ranks_by_draw(x,y):
    target=_midrank(y)
    return np.concatenate([_midrank(chunk)@target.T for chunk in np.array_split(x,1+len(x)//4096)])


def _weights(n):
    ids=np.random.default_rng(SEED).integers(n,size=(DRAWS,n))
    hist=np.zeros((DRAWS,n),dtype=np.int16)
    np.add.at(hist,(np.arange(DRAWS)[:,None],ids),1)
    assert (hist.sum(1)==n).all()
    return np.concatenate([np.full((1,n),1/n),(1-np.eye(n))/(n-1),hist.astype(np.float64)/n],axis=0)


def _slice(label):
    return slice(None) if label=='DEV' else slice(0,24) if label=='DEV2' else slice(24,48)


def _values(c,group):
    pairs=c['pairrows'];rules=c['rules'];sel=_slice(group)
    u=np.stack([np.asarray(p['U'],dtype=np.float64)[:,:,sel] for p in pairs]) # A x g x endpoint x parent
    true=u[:,:,1]-u[:,:,0]
    true=np.concatenate([true,(true[:,0]-true[:,1])[:,None]],axis=1) # A x 3 x parent
    pred=np.array([[[q['pred'][k][g]['delta'] for g in rules]+[q['pred'][k]['I']]
                    for q in pairs] for k in METRICS]) # K x A x 3
    choose=np.array([[[int(q['pred'][k][g]['choice']==q['pair']['b']) for g in rules]
                      for q in pairs] for k in METRICS],dtype=int)
    # Under deployment rule 1 use each rule's OWN risk calibrated at 1. Keep the reverse column separate.
    by_arm=u[np.arange(len(pairs))[None,:],1,choose[:,:,1],:]
    from_left=u[np.arange(len(pairs))[None,:],1,choose[:,:,0],:]
    return true,pred,choose,by_arm,from_left


def _discrete_counts(delta):
    s=signs(delta)
    return dict(win=int((s>0).sum()),loss=int((s<0).sum()),tie=int((s==0).sum()))


def _point(draws,n):
    sample=draws[n+1:];valid=sample[np.isfinite(sample)]
    q=np.quantile(valid,[.025,.975,.025/4,1-.025/4]) if len(valid) else [float('nan')]*4
    clean=lambda x:float(x) if np.isfinite(x) else None
    row=dict(value=clean(draws[0]),lo95=clean(q[0]),hi95=clean(q[1]),
             lo_adj=clean(q[2]),hi_adj=clean(q[3]),boot_valid=len(valid))
    if len(valid)!=DRAWS:
        # Never silently discard undefined rank draws in inferential intervals.
        row.update(lo95=None,hi95=None,lo_adj=None,hi_adj=None)
    return row


def _one(c,group,weights,arrays):
    true,pred,choose,arm,from_left=_values(c,group)
    lo,hi=c['rules'];a=true.shape[0];n=true.shape[-1]
    label=dict(tag=c['tag'],codec=c['codec'],rate=c['rate'],group=group)
    assert weights.shape==(DRAWS+n+1,n)
    observed=true.mean(axis=2)
    curves={}
    for idx,name in enumerate(AXES):
        # Shape draws x actions. Identical parent weights on all configurations.
        raw=weights@true[:,idx,:].T
        raw[0]=observed[:,idx]
        estimated=.5*(1+(signs(raw)@signs(pred[:,:,idx]).T)/a)
        corr=_ranks_by_draw(raw,pred[:,:,idx]) if name=='interaction' else None
        for k,metric in enumerate(METRICS):
            curves['accuracy_'+name,metric]=estimated[:,k]
            if name=='interaction':
                curves['rank_interaction',metric]=corr[:,k]
                if k:curves['alpha_minus_accuracy',metric]=estimated[:,0]-estimated[:,k]
    levels=arm.mean(1,dtype=np.float64)
    effects=levels[0]-levels
    for k,metric in enumerate(METRICS):
        curves['U_at_right',metric]=weights@levels[k]
        curves['switch_left_to_right',metric]=weights@(levels[k]-from_left[k].mean(0))
        if k:curves['alpha_minus_U',metric]=weights@effects[k]
    for j,q in enumerate(c['pairrows']):
        pair=q['pair']
        for k,metric in enumerate(METRICS):
            row=dict(**label,id=pair['id'],action_index=j,metric=metric,
                 a=pair['a'],b=pair['b'],old_a=int(bool(pair['old_a'])),old_b=int(bool(pair['old_b'])),
                 changed_sources=' '.join(map(str,pair['changed'])),
                 left_rule=lo,right_rule=hi,choice_left=int(choose[k,j,0]),choice_right=int(choose[k,j,1]),
                 u_at_right=float(arm[k,j].mean()),alpha_minus_U=float((arm[0,j]-arm[k,j]).mean()),
                 changed_vs_alpha=int(choose[k,j,1]!=choose[0,j,1]))
            for i,axis in enumerate(AXES):
                row['true_'+axis]=float(observed[j,i]);row['predict_'+axis]=float(pred[k,j,i])
                row['accuracy_'+axis]=float(score(observed[j,i],pred[k,j,i]))
            arrays['pairs'].append(row)
    for k,method in enumerate(METRICS):
        v=observed[:,2];p=pred[k,:,2]
        arrays['coverage'].append(dict(**label,metric=method,n_pairs=a,n_parents=n,
                true_ties=int((signs(v)==0).sum()),prediction_ties=int((signs(p)==0).sum()),
                ties_either=int(((signs(v)==0)|(signs(p)==0)).sum()),
                wrong=int((score(v,p)==0).sum()),correct=int((score(v,p)==1).sum()),
                closest_true=float(v[np.argmin(abs(v))]),closest_true_id=c['pairrows'][int(np.argmin(abs(v)))]['pair']['id'],
                closest_prediction=float(p[np.argmin(abs(p))]),
                closest_prediction_id=c['pairrows'][int(np.argmin(abs(p)))]['pair']['id'],
                different_right_vs_alpha=int(np.count_nonzero(choose[k,:,1]!=choose[0,:,1])),
                choose_different_by_policy=int(np.count_nonzero(choose[k,:,0]!=choose[k,:,1])),
                **_discrete_counts(effects[k])))
    return curves,levels


def _combine(parts):
    # No reweighting by the number of pairs or partially available checkpoints.
    curves={k:np.mean([p[0][k] for p in parts],axis=0) for k in parts[0][0]}
    levels=np.mean([p[1] for p in parts],axis=0)
    return curves,levels


def _emit(label,part,parents,arrays,excluded=None):
    curves,levels=part
    n=len(parents)
    for (endpoint,metric),x in sorted(curves.items()):
        row=dict(**label,endpoint=endpoint,metric=metric,n_parents=n)
        if excluded is not None:
            arrays['drop_model'].append(dict(**row,excluded=excluded,
                value=float(x[0]) if np.isfinite(x[0]) else None))
            continue
        arrays['summary'].append(dict(**row,**_point(x,n)))
        for j,parent in enumerate(parents):
            arrays['drop_parent'].append(dict(**row,parent=parent,
                value=float(x[j+1]) if np.isfinite(x[j+1]) else None))
    if excluded is not None:return
    for k,method in enumerate(METRICS):
        effects=levels[0]-levels[k]
        for p,parent in enumerate(parents):
            arrays['parents'].append(dict(**label,parent=parent,metric=method,
                    selected_U=float(levels[k,p]),alpha_minus_U=float(effects[p])))
        if k:
            arrays['value'].append(dict(**label,method=method,**_discrete_counts(effects),
                      alpha_minus_U=float(effects.mean()),n_parents=n))


def _write_rows(dest,label,rows):
    if not rows:return
    path=dest/('b3_'+label+'.csv')
    with path.open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def aggregate(collected,dest):
    """Emit six endpoint families, coverage and sensitivity checks. Return summary rows."""
    parents=[p['parent'] for p in _allow()]
    partitions={}
    collection=list(collected)
    if not collection:raise ValueError('empty condition list')
    for c in collection:
        if c['parents']!=parents:raise ValueError('different or misordered DEV identities')
        if not c['pairrows']:raise ValueError(('no eligible B3 pairs',c['tag'],c['rate']))
        tag=c['tag'];cfg=(c['codec'],c['rate'],tag=='Q')
        group=partitions.setdefault(cfg,{})
        if tag in group:raise ValueError(('duplicate condition',cfg,tag))
        group[tag]=c
    arrays={k:[] for k in ('summary','pairs','coverage','parents','value','drop_parent','drop_model')}
    weights={size:_weights(size) for size in (24,48)}
    for (codec,rate,qwen),members in partitions.items():
        for group in GROUPS:
            ids=parents[_slice(group)]
            pieces={}
            for tag,c in members.items():
                parts=_one(c,group,weights[len(ids)],arrays)
                pieces[tag]=parts
                label=dict(tag=tag,codec=codec,rate=rate,group=group)
                _emit(label,parts,ids,arrays)
            if codec=='rot' and not qwen and set(members)==set(CHECKPOINTS):
                label=dict(tag='Gemma4models',codec=codec,rate=rate,group=group)
                _emit(label,_combine([pieces[m] for m in CHECKPOINTS]),ids,arrays)
                for excluded in CHECKPOINTS:
                    _emit(label,_combine([pieces[m] for m in CHECKPOINTS if m!=excluded]),ids,arrays,excluded)
            del pieces
    directory=d._safe_dir(dest,True)
    for name,rows in arrays.items():_write_rows(directory,name,rows)
    manifest=dict(script=d.sha(d._read(d.ROOT/'dp10_score.py')),seed=SEED,draws=DRAWS,zero=d.EPS,
                  allow=d.sha(d._read(d.ROOT/'allow10.json')),
                  sources=[{k:v for k,v in c.items() if k not in ('pairrows','parents')} for c in collection],
                  outputs={name:dict(rows=len(rows),sha=d.sha(d._read(directory/('b3_'+name+'.csv'))))
                           for name,rows in arrays.items() if rows})
    d._write(directory/'b3_audit.json',manifest)
    note="""# B3 离线预测核验

只含旧开发父文档。DEV2 为起始 24 页，DEV1 为后 24 页，DEV 按父文档合并。逐模型先在同一动作对内比较，再对所有已锁动作对等权平均。Gemma4models 仅在 B、E、N、M 四个旋转码检查点均齐时计算，检查点等权。其他编码器和 Qwen 单列。

- b3_summary.csv 的 alpha_minus_U 对 mse 是主预测净收益 P_U。alpha_minus_accuracy 为交互方向准确率差，均取 alpha 减列出的对照。U_at_right 是同一右列读法下，按本指标右列校准选择的布局得分。switch_left_to_right 保持右列部署，比较右列选择减左列选择。左、右指 LS/IP 或 RTN/SHIFT。
- accuracy_interaction 对照校准交互风险差与开发两读法的实际收益差。任一方向的绝对值不超过 1e−10 记平，给 0.5 分。方向按锚点到邻居。连续秩相关使用 Spearman，零带内置零，同值取平均秩。常量向量的相关系数不定义。任一次重抽不定义时不报该项区间，boot_valid 留下有效次数。
- b3_pairs.csv 每个交换一行每个方法，choice 的 0 代表锚点，1 代表邻居。b3_coverage.csv 保留平局、选择分歧和最接近零的交换。b3_parents.csv 留每个父文档的选择净收益，b3_value.csv 汇总胜负平。相同动作的零差保留。b3_drop_parent.csv、b3_drop_model.csv 为删页和去单模型重算。
- 父源配对重抽 50,000 次，种子 6122811。同一抽样权重覆盖所有动作、模型及规则，逐抽重算真实方向与准确率。lo95、hi95 为普通 95% 百分位，lo_adj、hi_adj 为两端 0.025/4 的固定四项控制区间。仅预定指标作主检，其他结果均为描述性诊断。
"""
    with (directory/'b3_notes.md').open('x',encoding='utf8') as f:f.write(note)
    return arrays['summary']

