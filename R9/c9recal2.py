"""One additional exact-unary calibration from CC with a fixed R9 action menu.

python -B c9recal.py Fit/c54 Recal
python -B c9recal.py --review Fit/c54 Recal
Only R5's 12 calibration pages are used. No task labels or candidate outcomes.
"""
import sys
import json
import itertools
import time
import hashlib
import os
from collections import defaultdict
from pathlib import Path

if os.name=='nt':
    os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch
import numpy as np
import c9math as cm
import c9dp as dp
import core9 as c


def freeze(layout):
    return tuple(map(tuple,layout))


def loose(key):
    return [list(v) for v in key]


def local_keys(anchor,menu):
    return [[anchor[:i]+(tuple(a),)+anchor[i+1:] for a in opts] for i,opts in enumerate(menu)]


def same_arrays(a,b):
    assert np.allclose(a,b,atol=2e-12,rtol=1e-11),np.max(np.abs(np.array(a)-np.array(b)))


def checked(path):
    """Validate original persisted data and reproduce first-round CC from its unaries."""
    src=Path(path); env=c.read(src.parent/'env.json')
    clock=c.read(src/'time.json')
    for file,h in clock['artifacts'].items():
        assert Path(file).name==file and c.digest(src/file)==h,file
    meta=c.read(src/'meta.json')
    tag,cap,n=meta['tag'],meta['cap'],meta['count']
    assert tag=='B' and n==12 and env['tf32'] is False
    assert env['stamp']['split']==c.digest(c.P/'split.json')
    assert env['stamp']['base']==c.digest(c.P/'cal0.json')
    assert env['stamp']['core']==c.digest(c.__file__)
    assert env['deps']['c9math.py']==c.digest(cm.__file__)
    assert env['deps']['c9dp.py']==c.digest(dp.__file__)
    assert env['stamp']['script']==c.digest(c.P/'c9fit.py')
    assert meta['anchor']==c.anchors(tag,cap)
    assert meta['menu']==[[list(a) for a in x] for x in c.menus(meta['anchor'])]
    assert meta['parents']==c.SPLIT['ring']
    assert meta['width']==[1+int(i in (4,9,14)) for i in range(15)]
    pages=[c.read(src/f'page{i:02d}.json') for i in range(n)]
    for i,q in enumerate(pages):
        ref=c.SPLIT['calibration'][tag][i]
        assert all(q[k]==v for k,v in ref.items())
        assert q['index']==i and q['parent']==meta['parents'][i] and q['zero_inject_equal']
        assert q['teacher_argmax'] and len(q['raw'])==len(meta['menu'])
    layouts=c.read(src/'layouts.json')
    _,w=dp.folds(n)
    arr=stored_unary(pages,'CC')
    _,acts=dp.solve_many(meta['width'],cap,meta['menu'],[w@u for u in arr],meta['S'])
    assert acts.tolist()==c.read(src/'folds.json')['methods']['CC']['leave_ids']
    assert layouts['CC']==decode(meta['menu'],acts[0])
    return dict(env=env,meta=meta,layouts=layouts,pages=pages,
                integrity={k:c.digest(src/k) for k in ('time.json','layouts.json','meta.json')})


def stored_unary(pages,k):
    return [np.array([p['U'][k][i] for p in pages],float) for i in range(len(pages[0]['U'][k]))]


def ledger(fit):
    """Map every old, actual compressed forward to 12 raw per-position KL arrays."""
    m=fit['meta']; pages=fit['pages']
    keys=local_keys(freeze(m['anchor']),m['menu'])
    bank={}
    for i,opt in enumerate(keys):
        for j,key in enumerate(opt):
            raw=[p['raw'][i]['CC_D'][j] for p in pages]
            assert all(len(x)==p['T'] and np.isfinite(x).all() for x,p in zip(raw,pages))
            if key in bank:
                for a,b in zip(raw,bank[key]):same_arrays(a,b)
            else:bank[key]=raw
    anchor=freeze(m['anchor'])
    for x,p in zip(bank[anchor],pages):same_arrays(x,p['anchor_kl'])
    assert len(bank)==1+sum(len(x)-1 for x in keys)
    return bank


def read_fit(path,include45=True):
    root=Path(path)
    fit=checked(root)
    assert fit['meta']['cap']==54
    old=ledger(fit)
    other=root.parent/'c45'
    reused_other=0
    if include45 and (other/'time.json').is_file():
        sec=checked(other)
        assert sec['meta']['cap']==45 and fit['env']==sec['env']
        for a,b in zip(fit['pages'],sec['pages']):
            assert all(a[k]==b[k] for k in ('xhash','qid','src','parent','T','length','N','teacher_argmax'))
        before=len(old)
        for k,z in ledger(sec).items():
            if k in old:
                for a,b in zip(z,old[k]):same_arrays(a,b)
            else:old[k]=z
        reused_other=len(old)-before
        fit['source45']=sec['integrity']
    fit['available45']=reused_other
    return fit,old


def u_from_ledger(anchor,menu,bank):
    if anchor not in bank:raise ValueError('Unavailable deletion-fold anchor')
    keys=local_keys(anchor,menu)
    if any(key not in bank for src in keys for key in src):
        raise ValueError('Incomplete single-source table')
    def mean(key):
        return np.array([np.asarray(v,dtype=np.float64).mean() for v in bank[key]],float)
    base=mean(anchor)
    return [np.stack([mean(k)-base for k in src],axis=1) for src in keys]


def decode(menu,indices):
    return [list(opts[int(i)]) for opts,i in zip(menu,indices)]


def solve(m,U,weights,allow=None):
    menu=m['menu']
    sub=[[j for j,a in enumerate(x) if allow is None or allow(i,*a)] for i,x in enumerate(menu)]
    if any(not x for x in sub):return None
    options=[[menu[i][j] for j in x] for i,x in enumerate(sub)]
    try:
        values,chosen=dp.solve_many(m['width'],m['cap'],options,
                    [weights@a[:,sub[i]] for i,a in enumerate(U)],m['S'])
    except ValueError as exc:
        if 'Infeasible' not in str(exc):raise
        return None
    acts=np.stack([np.take(x,chosen[:,i]) for i,x in enumerate(sub)],axis=1)
    return values,acts


def consensus(m,U,drops):
    """Nested leave-two voting. An outer fold's pages cannot enter an inner vote."""
    n=len(U[0]); universe=set(range(n))
    all_keys=list(itertools.chain.from_iterable(itertools.combinations(range(n),d) for d in (2,3,4)))
    ix={d:j for j,d in enumerate(all_keys)}
    W=np.ones((len(all_keys),n))
    for j,d in enumerate(all_keys):W[j,list(d)]=0.
    W/=W.sum(1,keepdims=True)
    _,inner=solve(m,U,W)
    grouped=[]
    for outer in drops:
        rest=sorted(universe-set(outer))
        positions=[ix[tuple(sorted(list(outer)+list(two)))] for two in itertools.combinations(rest,2)]
        grouped.append(inner[positions])
    costs=[np.stack([(votes[:,i,None]!=np.arange(len(src))[None]).sum(0)
                     for votes in grouped]) for i,src in enumerate(m['menu'])]
    values,acts=dp.solve_many(m['width'],m['cap'],m['menu'],costs,m['S'])
    return values,acts


def describe(m,drops,values,acts,U=None):
    best=acts[0]; result=dict(ids=acts.tolist(),optimum=values.tolist())
    if U is not None:
        per=sum(a[:,j] for a,j in zip(U,best))
        _,W=dp.folds(len(per))
        gap=W@per-values
        assert min(gap)>-1e-9
        result.update(cost_by_page=per.tolist(),concentration=dp.contributions(per),
                      in_fold_fixed_excess=gap.tolist())
    for k in (1,2):
        rows=np.array([len(d)==k for d in drops])
        diff=acts[rows]!=best
        result['omit'+str(k)]=dict(n=int(rows.sum()),changed=int(diff.any(1).sum()),
               center_changed=int(diff[:,m['S']].sum()),max_sources=int(diff.sum(1).max()),
               worst_excess=float(gap[rows].max()) if U is not None else None)
    return result


def solve_all(fit,bank):
    m=fit['meta']; menu=m['menu']
    a0=freeze(m['anchor']); a1=freeze(fit['layouts']['CC'])
    drops,W=dp.folds(m['count'])
    A=stored_unary(fit['pages'],'CC')
    F=stored_unary(fit['pages'],'CF')
    for x,y in zip(A,u_from_ledger(a0,menu,bank)):same_arrays(x,y)
    B=A if a1==a0 else u_from_ledger(a1,menu,bank)
    mix=[.5*(a+b) for a,b in zip(A,B)]
    cost={'CC':A,'CC2':B,'CF':F,'CCmix':mix}
    layouts={'C0':loose(a0)}
    details={}
    for k,U in cost.items():
        restrictions=[('',None)]
        if k!='CCmix':
            restrictions.extend([('_K',lambda i,k,v:k>=v),('_V',lambda i,k,v:k<=v),
                                 ('_sym',lambda i,k,v:k==v)])
        for suffix,allow in restrictions:
            z=solve(m,U,W,allow)
            if z is None:continue
            values,acts=z
            layouts[k+suffix]=decode(menu,acts[0])
            details[k+suffix]=describe(m,drops,values,acts,U)
    assert layouts['CC']==fit['layouts']['CC'] and layouts['CF']==fit['layouts']['CF']
    if a0==a1:assert layouts['CC2']==layouts['CC']==layouts['CCmix']
    val,ids=consensus(m,A,drops)
    layouts['CCbag']=decode(menu,ids[0])
    details['CCbag']=describe(m,drops,val,ids)
    for name,lo in layouts.items():
        assert c.units(m['width'],lo)==m['cap'] and all(a in x for a,x in zip(lo,menu))
    # Recompute a second step after outer deletion only when its whole new
    # neighborhood has been measured. No old table masquerades as recalibration.
    replay={}
    lookup={a0:A,a1:B}
    for j,d in enumerate(drops):
        cur=freeze(decode(menu,details['CC']['ids'][j]))
        if cur not in lookup:
            try:lookup[cur]=u_from_ledger(cur,menu,bank)
            except ValueError:lookup[cur]=None
        replay[j]=None if lookup[cur] is None else solve(m,lookup[cur],W[j:j+1])[1][0].tolist()
    report=dict(fixed_initial_C0=True,drop_pages=drops,details=details,
                second_step_by_fold=list(replay.values()),conditional_on_full_CC=True,
                unavailable_anchors=sum(x is None for x in replay.values()))
    return layouts,report,B

class Evaluate:
    def __init__(self,fit):
        self.fit=fit
        self.model=None
        self.inputs={}
        self.stats=[]
        self.load_s=0.
        self.begin=time.perf_counter()

    def load(self):
        import engine4 as e
        import quant,bits
        for mod in (e,quant,bits):
            assert self.fit['env']['deps'][Path(mod.__file__).name]==c.digest(mod.__file__)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        t=time.perf_counter()
        self.model=e.Model('B')
        self.load_s=c.cuda()-t
        stamp=self.fit['env']['stamp']
        for k,v in self.model.env.items():
            assert stamp[k]==v,('fit/runtime mismatch',k)
        assert self.fit['meta']['width']==[w//min(self.model.rule['price']) for w in self.model.rule['price']]

    @torch.no_grad()
    def measure(self,bank,keys,folder,stage):
        assert all(key not in bank for key in keys)
        if not keys:return
        if self.model is None:self.load()
        assert len(set(keys))==len(keys)
        for k in keys:bank[k]=[]
        start=c.cuda()
        itr=c.pages(self.model,'cal') if not self.inputs else None
        for i,row in enumerate(self.fit['pages']):
            before=c.cuda()
            if i not in self.inputs:
                page=next(itr)
                x,T=cm.teacher(page)
                assert (page.src,page.idx,page.N,page.qs[0]['id'],x.size(1),T)==(
                    row['src'],i,row['N'],row['qid'],row['length'],row['T'])
                assert hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()==row['xhash']
                zF=cm.forward(page,x,T,None)
                assert zF.argmax(-1).tolist()==row['teacher_argmax']
                # Identity check on teacher probabilities beyond the top-1 id.
                _,top=cm.bucket(zF.double().softmax(-1),8,True)
                for a,b in zip(top,row['top_basis']):
                    assert a['top']==b['top']
                    same_arrays(a['mass'],b['mass'])
                self.inputs[i]=(page,x,T,zF)
            page,x,T,zF=self.inputs[i]
            ready=c.cuda()
            trials=[]
            for key in keys:
                z=cm.forward(page,x,T,loose(key))
                trials.append(cm.loss(zF,z,per_token=True))
            vals=torch.stack(trials).tolist()
            assert np.isfinite(vals).all()
            for key,v in zip(keys,vals):bank[key].append(v)
            end=c.cuda()
            rec=dict(stage=stage,index=i,src=page.src,history=row['xhash'],T=T,orders=[c.identity(k) for k in keys],
                     per_token=vals,capture_teacher_s=ready-before,new_forwards=len(keys),forward_s=end-ready,
                     peak_bytes=int(torch.cuda.max_memory_allocated()))
            c.write(folder/(stage+f'{i:02d}.json'),rec)
            self.stats.append({k:v for k,v in rec.items() if k not in ('orders','per_token')})
            print('recal',stage,i,len(keys),round(end-before,3),flush=True)
        if itr is not None:itr.close()
        print(stage,'calls',len(keys)*len(self.fit['pages']),'elapsed',round(c.cuda()-start,2),flush=True)


def unique_groups(fit,layouts):
    pool=defaultdict(list)
    for group,cands in [('new',layouts),('fit',fit['layouts']),('base',c.BASE['B']['54'])]:
        for k,v in cands.items():pool[freeze(v)].append(group+'.'+k)
    return [dict(identity=c.identity(k),names=names) for k,names in pool.items() if any(x.startswith('new.') for x in names)]


def stop_result(layouts,bank):
    agreed={k:freeze(layouts[k]) for k in ('C0','CC','CC2')}
    text=('fixed_at_initial_anchor' if agreed['C0']==agreed['CC'] else
          'fixed_after_one_recalibration' if agreed['CC']==agreed['CC2'] else
          'two_cycle' if agreed['C0']==agreed['CC2'] else 'distinct_second_step')
    vals={name:np.asarray([np.mean(x,dtype=np.float64) for x in bank[key]]) for name,key in agreed.items()}
    diffs={}
    for left,right in [('CC','C0'),('CC2','CC'),('CC2','C0')]:
        delta=vals[left]-vals[right]
        diffs[left+'_minus_'+right]=dict(per_page=delta.tolist(),**dp.contributions(delta))
    return dict(status=text,locked_means={k:float(v.mean()) for k,v in vals.items()},
                differences=diffs,action_changed=[i for i,(a,b) in enumerate(zip(agreed['CC'],agreed['CC2'])) if a!=b],
                post_lock_only=True)


def run(path,dest):
    start=time.perf_counter()
    cpu=time.process_time()
    fit,bank=read_fit(path)
    d=Path(dest)
    d.mkdir(parents=True,exist_ok=False)
    m=fit['meta']
    a1=freeze(fit['layouts']['CC'])
    local=sorted(set(itertools.chain.from_iterable(local_keys(a1,m['menu']))))
    missing=[k for k in local if k not in bank]
    plan=dict(source=fit['integrity'],source45=fit.get('source45'),sha=c.digest(__file__),
              old_env=c.digest(Path(path).parent/'env.json'),old_layouts=len(bank),
              menu=m['menu'],first=m['anchor'],second=loose(a1),width=m['width'],cap=m['cap'],
              old_keys=sorted(c.identity(k) for k in bank),needed=len(local),
              reuse=len(local)-len(missing),new=missing,model='B',cal_n=12)
    c.write(d/'plan.json',plan)
    print('recal plan',len(local),'known',plan['reuse'],'new',len(missing),flush=True)
    model=Evaluate(fit)
    model.measure(bank,missing,d,'cal')
    dp_start=time.perf_counter()
    layouts,folds,B=solve_all(fit,bank)
    dps=time.perf_counter()-dp_start
    for k,v in dict(layouts=layouts,folds=folds,aliases=unique_groups(fit,layouts),
                    source_costs=dict(relative_to=loose(a1),CC2_by_source=[x.tolist() for x in B])).items():
        c.write(d/(k+'.json'),v)
    candidate_lock=dict(utc=time.time(),algorithm='one further pass on the identical Fit/c54 action menu',
                        files={p.name:c.digest(p) for p in sorted(d.glob('*.json'))})
    c.write(d/'layouts.lock.json',candidate_lock)
    # All choices and their statistics are irrevocably locked before the single
    # candidate truth read. Nothing below can update a layout or a tuning rule.
    k=freeze(layouts['CC2']); truth_missing=[k] if k not in bank else []
    model.measure(bank,truth_missing,d,'postlock')
    for name,h in candidate_lock['files'].items():assert c.digest(d/name)==h
    truth=stop_result(layouts,bank)
    c.write(d/'postlock_truth.json',dict(**truth,utc=time.time(),
          layout_lock=c.digest(d/'layouts.lock.json'),read_from_existing=not truth_missing,
          per_token={key:bank[freeze(layouts[key])] for key in ('C0','CC','CC2')}))
    timing=dict(new_calibration_forwards=12*len(missing),new_postlock_forwards=12*len(truth_missing),
                model_loaded=model.model is not None,load_s=model.load_s,dp_s=dps,
                teacher_forced=len(model.inputs),prefix_captures=len(model.inputs),
                teacher_greedy_steps=sum(len(p.teacher()[0]['ids'])+int(p.teacher()[0]['eos'])
                                         for p,x,T,z in model.inputs.values()),
                pages=model.stats,wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                files={p.name:c.digest(p) for p in sorted(d.glob('*.json'))})
    c.write(d/'time.json',timing)
    print('completed',truth['status'],truth['locked_means'],flush=True)


def review(path,dest):
    d=Path(dest)
    plan=c.read(d/'plan.json')
    clock=c.read(d/'time.json')
    for k,v in clock['files'].items():assert c.digest(d/k)==v
    fit,bank=read_fit(path,include45=plan['source45'] is not None)
    assert plan['source']==fit['integrity'] and plan['source45']==fit.get('source45')
    assert plan['old_keys']==sorted(c.identity(k) for k in bank)
    assert plan['sha']==c.digest(__file__)
    cand=c.read(d/'layouts.lock.json')
    for k,v in cand['files'].items():assert c.digest(d/k)==v
    def updates(keys,stage):
        if not keys:return
        assert all(key not in bank for key in keys)
        for key in keys:bank[key]=[]
        for i,p in enumerate(fit['pages']):
            r=c.read(d/(stage+f'{i:02d}.json'))
            assert r['orders']==[c.identity(k) for k in keys]
            assert r['src']==p['src'] and r['history']==p['xhash'] and r['index']==i
            for k,val in zip(keys,r['per_token']):
                assert len(val)==p['T'] and np.isfinite(val).all()
                bank[k].append(val)
    updates([freeze(k) for k in plan['new']],'cal')
    layouts,folds,B=solve_all(fit,bank)
    assert layouts==c.read(d/'layouts.json')
    for a,b in zip(B,c.read(d/'source_costs.json')['CC2_by_source']):same_arrays(a,b)
    check=c.read(d/'postlock_truth.json')
    assert check['utc']>=cand['utc'] and check['layout_lock']==c.digest(d/'layouts.lock.json')
    key=freeze(layouts['CC2'])
    if key not in bank:updates([key],'postlock')
    truth=stop_result(layouts,bank)
    assert truth['status']==check['status']
    for k,v in truth['locked_means'].items():same_arrays(v,check['locked_means'][k])
    return dict(identity=unique_groups(fit,layouts),post_lock=truth,
                differs_from_CC={k:sum(a!=b for a,b in zip(v,layouts['CC'])) for k,v in layouts.items()},
                omissions={k:[v['omit1']['changed'],v['omit2']['changed']] for k,v in folds['details'].items()},
                unavailable_reanchored_folds=folds['unavailable_anchors'],
                calls={k:clock[k] for k in ('new_calibration_forwards','new_postlock_forwards',
                                         'teacher_forced','teacher_greedy_steps','wall_s')})


if __name__=='__main__':
    if sys.argv[1]=='--review':print(json.dumps(review(*sys.argv[2:]),indent=1))
    else:run(*sys.argv[1:])

