"""R8 CPU-only calibration audit. Does not read new dialog/confirm outputs, predictions do not enter selection.
Run: python -I -B audit_loo.py. Uses NumPy, Python standard library and local frozen bits.py.
"""
import json,sys,itertools,hashlib,collections
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
sys.path.insert(0,str(BASE))
import bits
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def blob(o):return hashlib.sha256((json.dumps(o,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
def load(tag):
    fi=BASE/'results'/f'Dev{tag}.json'
    old=BASE.parent/'R6'/'results'/('Price'+('Fix'if tag=='B'else'')+tag+'.json')
    d,r=map(lambda p:json.loads(p.read_bytes()),(fi,old))
    env=d["env"]
    ref=r['env']
    fit=env['fit']
    assert fit['origin']==r['attestation']['env']
    assert ref['prior']==env['prior'] and len(fit['cal'])==len(ref['cal'])==12
    assert all(a['src']==b['src'] and a['qid']==b['qid']for a,b in zip(fit['cal'],ref['cal']))
    assert len(set(r['src']for r in fit['cal']))==12
    assert len(d['items'])==96 and len(set(x['source']for x in d['items']))==96
    assert not set(r['src']for r in fit['cal'])&set(x['source']for x in d['items'])
    assert env['solver']==digest(BASE/'bits.py') and env['train']==digest(BASE/'train8.py')
    assert env['quant']==digest(BASE/'quant.py') and env['driver']==digest(BASE/'develop.py')
    assert ref['algorithm']==digest(BASE.parent/'R6'/'value_plan.py')
    flags=dict(dev_sha=digest(fi),price_sha=digest(old),r6env=ref['algorithm'],
               old_ser=blob(ref)==fit['origin'],dev_ser=blob(env)==d['attestation']['env'])
    return d,ref,flags
options=list(itertools.product(range(2,7),repeat=2))
assert list(bits.OPTIONS)==options
def pvec(layout):return tuple(tuple(map(int,t)) for t in layout)
def independent_dp(loss,w):
    # Enumerate all 25 options with an independent cost-indexed vector recurrence.
    budget=6*sum(w)
    best=np.full(budget+1,np.inf)
    best[0]=0
    for wid,row in zip(w,loss):
        nxt=np.full(budget+1,np.inf)
        for j,(k,v) in enumerate(options):
            c=wid*(k+v)
            nxt[c:]=np.minimum(nxt[c:],best[:-c]+row[j])
        best=nxt
    return float(best[budget]),float(best.min())
def eval_loss(matrix,layout):return float(sum(row[options.index(tuple(z))]for row,z in zip(matrix,layout)))
def add_decomp(M):
    cube=M.reshape(len(M),5,5)
    add=cube.mean(1,keepdims=True)+cube.mean(2,keepdims=True)-cube.mean((1,2),keepdims=True)
    # Constant per-source shift preserves all layout preferences.
    add -= np.minimum(0,add.min((1,2),keepdims=True))
    return add.reshape(len(M),25)
def recompute(d,ref,subset,fix_meas=False):
    fit=d['env']['fit']
    meta=ref['prior']
    idx=np.asarray(subset,int)
    owner=np.array(meta['owner'])
    n=len(meta['price'])
    assert owner[:n].tolist()==list(range(n))
    a=np.asarray([o['metric']for o in fit['cal']],float)[idx]
    assert a.shape[1:]==(meta['n'],26) and a.min()>=0 and np.isfinite(a).all()
    allcurves=np.stack([a[:,owner==j,:].sum(1)for j in range(n)],1).mean(0)
    wcurves=a[:,:n].mean(0)
    sel=np.arange(12)if fix_meas else idx
    upstream=ref['cal']
    J=np.array([o['source']for o in upstream])[sel].mean(0)
    layer=np.array([o['read']for o in upstream])[sel].mean(0)
    W=layer[:n]
    R=np.bincount(owner,weights=layer,minlength=n)
    vals=dict(joint=J.tolist(),read=R.tolist(),writer=W.tolist())
    if len(sel)==12:
        for k,z in vals.items():np.testing.assert_allclose(ref['policy']['measures'][k],z,atol=1e-12,rtol=1e-10)
    ratio=lambda y:y[:,1:]/np.maximum(1e-12,y[:,:1])
    g=ratio(allcurves)
    h=ratio(wcurves)
    mr=np.bincount(owner)*np.where(np.isin(np.arange(n),meta['sources']['global']),6.,1.)
    std=np.array([4.**(-i)+4.**(-j)for i,j in options])
    loss={'raw':allcurves[:,1:],'credit':J[:,None]*g,'read':R[:,None]*g,
          'writer':W[:,None]*h,'joint_rate':J[:,None]*std,'prior':mr[:,None]*std,
          'Jw':J[:,None]*h,'Wall':W[:,None]*g,'add':J[:,None]*add_decomp(g)}
    w=[int(x//min(meta['price']))for x in meta['price']]
    layouts=bits.assign(meta,dict(policy=dict(measures=vals)),[fit['cal'][j]for j in idx])
    if len(idx)==12:assert layouts==fit['layouts']
    for k in ['Jw','Wall','add']:layouts[k]=bits.solve(meta,loss[k])
    gaps={}
    for key,table in loss.items():
        here=eval_loss(table,layouts[key])
        exact,slack=independent_dp(table,w)
        assert np.isclose(here,exact,rtol=2e-11,atol=1e-15),(key,here,exact)
        gaps[key]=max(0.,exact-slack)
        assert sum(ww*sum(z)for ww,z in zip(w,layouts[key]))==6*sum(w)
    return dict(layouts=layouts,loss=loss,price=w,gap=gaps,
                  J=J,R=R,W=W,dense=allcurves,solo=wcurves)
def changes(lhs,rhs,w):
    a,c=np.array(lhs),np.array(rhs)
    ids=np.flatnonzero(np.any(a!=c,1)).tolist()
    move=np.dot(np.abs(a-c).sum(1),w)/(2*6*sum(w))
    return dict(owners=ids,nsrc=len(ids),cells=int((a!=c).sum()),moved=float(move),shared_change=bool(np.any(a[-2:]!=c[-2:])))
def equal_groups(layouts):
    x=collections.defaultdict(list)
    for k,v in layouts.items():x[pvec(v)].append(k)
    return [v for v in x.values() if len(v)>1]
def overall(values):
    return dict(mean=float(np.mean(values)),min=float(np.min(values)),max=float(np.max(values)))
def penalty_for_different(f,allowed):
    # Compare the best cost subject to deviating in at least one specified source.
    w=f["price"]
    full=f["layouts"]["credit"]
    target=f["loss"]["credit"]
    cap=6*sum(w)
    best=np.full((2,cap+1),np.inf)
    best[0,0]=0.
    for idx,(price,costs) in enumerate(zip(w,target)):
        nxt=np.full_like(best,np.inf)
        for pair,val in zip(options,costs):
            cost=price*sum(pair)
            changed=int(idx in allowed and list(pair)!=full[idx])
            for flag in [0,1]:
                to=flag|changed
                nxt[to,cost:]=np.minimum(nxt[to,cost:],val+best[flag,:-cost])
        best=nxt
    np.testing.assert_allclose(best[0,-1],eval_loss(target,full),atol=1e-15,rtol=1e-11)
    return float(best[1,-1]/best[0,-1]-1)
def run(tag):
    d,r,flags=load(tag)
    assert flags['old_ser'] and flags['dev_ser']
    allcal=recompute(d,r,list(range(12)))
    folds=[recompute(d,r,[z for z in range(12) if z!=i])for i in range(12)]
    fixed=[recompute(d,r,[z for z in range(12) if z!=i],True)for i in range(12)]
    hold=np.array([x['metric']for x in d["env"]["fit"]["cal"]])
    md=d['env']['prior'];ow=np.asarray(md['owner']);w=allcal['price']
    n=len(w)
    hold=np.stack([hold[:,ow==i,1:].sum(1) for i in range(n)],1)
    hold_credit=np.stack([f['J'][:,None]*hold[j]/np.maximum(1e-12,f['dense'][:,:1]) for j,f in enumerate(folds)])
    names=list(allcal["layouts"])
    allplans=allcal["layouts"]
    frozen=list(d["env"]["fit"]["layouts"])
    L=allplans["credit"]
    assert all(o["answers"]["credit"]==o["answers"]["dup"] for o in d["items"])
    summary=dict(source=flags,sources=n,plan=allplans,aliases=equal_groups(allplans),
                 n_unique_frozen=len({pvec(allplans[k])for k in frozen}),
                 rates={k:sum(w[j]*sum(value)for j,value in enumerate(plan))for k,plan in allplans.items()},
                 denominators={'all':overall(allcal['dense'][:,0]),'writer':overall(allcal['solo'][:,0])},
                 equal_budget_max_gap=max(m for f in [allcal]+folds+fixed for m in f['gap'].values()),
                 folds=[dict(omitted=j,plans=f['layouts'],same=equal_groups(f['layouts']))for j,f in enumerate(folds)],
                 fixed_J_folds=[f['layouts']for f in fixed],
                 stats={},pair_observed={},train_loss_matrix={})
    for key,subset in [('any',set(range(n))),('last_global',{n-1}),('last_local',{n-2})]:
        summary['force_change_'+key]=dict(full=penalty_for_different(allcal,subset),
                    folds=[penalty_for_different(f,subset) for f in folds])
    for criterion,table in allcal['loss'].items():
        summary['train_loss_matrix'][criterion]={m:eval_loss(table,plan)for m,plan in allplans.items()}
    for x,y in itertools.combinations(frozen,2):
        pairs=[(o["answers"][x],o["answers"][y])for o in d["items"]]
        eq=sum(u==v for u,v in pairs)
        if allplans[x]==allplans[y]:assert eq==96
        summary['pair_observed'][x+':'+y]=dict(equal_actions=allplans[x]==allplans[y],
            answer_identical=eq,decoded_text_identical=sum(u['text']==v['text']for u,v in pairs))
    for k in names:
        plan=allplans[k]
        same_loo=[f['layouts'][k] for f in folds]
        fix_loo=[f['layouts'][k] for f in fixed]
        diff=[changes(plan,z,w) for z in same_loo]
        eq_credit=[p==f['layouts']['credit'] for p,f in zip(same_loo,folds)]
        budget=float(np.dot(w,np.array(plan).sum(1)))
        testc=[eval_loss(z,plan0) for z,plan0 in zip(hold_credit,same_loo)]
        testr=[eval_loss(z,plan0) for z,plan0 in zip(hold,same_loo)]
        summary['stats'][k]=dict(
            diff_vs_credit=changes(L,plan,w),joint_loo_exact=sum(z==plan for z in same_loo),
            fixed_loo_exact=sum(z==plan for z in fix_loo),joint_loo_unique=len(set(map(pvec,same_loo))),
            same_as_credit_across_folds=int(sum(eq_credit)),
            same_as_credit_fixed=sum(f['layouts'][k]==f['layouts']['credit']for f in fixed),
            per_owner_unchanged=(np.asarray(same_loo)==np.asarray(plan)).all(2).sum(0).tolist(),
            mean_matching_source_fraction=1-float(np.mean([z['nsrc']for z in diff]))/n,
            moved=overall([z['moved']for z in diff]),
            shared_pair_exact=sum(not z['shared_change']for z in diff),
            shared_global_exact=sum(z[-1]==plan[-1] for z in same_loo),
            shared_global_vs_credit=sum(z[-1]==f['layouts']['credit'][-1] for z,f in zip(same_loo,folds)),
            shared_end=[
                dict(most_common=collections.Counter(str(v[t])for v in same_loo).most_common())
                for t in [-2,-1]],
            train_credit=eval_loss(allcal['loss']['credit'],plan),
            loo_credit=testc,loo_raw=testr,
            holdout_credit=float(np.mean(testc)),holdout_raw=float(np.mean(testr)),
            budget=budget)
    return summary
if __name__=="__main__":
    out={t:run(t)for t in "BENM"}
    for tag,d in out.items():
        print('\n',tag,d['sources'],d['n_unique_frozen'],d['aliases'],'equal budget loss gap',d['equal_budget_max_gap'])
        base=d['stats']['credit']
        for name,row in d['stats'].items():
            if name in ('credit','u33','read','writer','joint_rate','Jw','Wall','add','raw','prior'):
                print(name,'changed',row['diff_vs_credit']['owners'],'stable',row['joint_loo_exact'],'fixed',row['fixed_loo_exact'],'unique',row['joint_loo_unique'],'match-credit',row['same_as_credit_across_folds'],'shared',row['shared_pair_exact'],'owner',round(row['mean_matching_source_fraction'],4),'moved%',round(100*row['moved']['mean'],3),
                      'train Δ%',round(100*(row['train_credit']/base['train_credit']-1),3),
                      'held Δ%',round(100*(row['holdout_credit']/base['holdout_credit']-1),3),
                      'held_raw Δ%',round(100*(row['holdout_raw']/base['holdout_raw']-1),3))
        print('vsread, vsjoint_rate',d['pair_observed']['credit:read'],d['pair_observed']['credit:joint_rate'])
    (HERE/'loo.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8')

