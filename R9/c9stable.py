"""Read-only independent checks for the fixed menu, costs, stability and deduplication.

python -B c9stable.py Fit [Recal]
The unrestricted reference uses a forward dictionary Bellman pass, not c9dp.
"""
from pathlib import Path
import sys,json,itertools,math,os
if os.name=='nt':os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import numpy as np
import c9audit


def get(p):
    return json.loads(Path(p).read_bytes())


def census(m,accept=lambda x:True):
    reach={0:1}; unrestricted=1
    for w,src in zip(m['width'],m['menu']):
        nxt={};restricted=[x for x in src if accept(x)]
        unrestricted*=len(restricted)
        for b,v in reach.items():
            for x in restricted:
                cost=b+w*sum(x)
                if cost<=m['cap']:nxt[cost]=nxt.get(cost,0)+v
        reach=nxt
    return dict(cartesian=unrestricted,exact=reach.get(m['cap'],0))


def reference(m,U,I=None):
    """Enumerate center actions. Left-to-right, one map per exact prefix cost."""
    S=m['S'];cap=m['cap'];best=None
    for h in range(len(m['menu'][S])):
        dp={0:(0.,())}
        for i,(w,opts) in enumerate(zip(m['width'],m['menu'])):
            nxt={}
            for j,x in enumerate(opts):
                if i==S and j!=h:continue
                price=w*sum(x); value=float(U[i][j])
                if I is not None and i!=S:value+=float(I[i][j,h])
                for b,(old,seq) in dp.items():
                    k=b+price
                    if k>cap:continue
                    cand=(old+value,seq+(j,))
                    if k not in nxt or nxt[k]>cand:nxt[k]=cand
            dp=nxt
        if cap in dp and (best is None or dp[cap]<best):best=dp[cap]
    if best is None:raise ValueError('No feasible action')
    return best


def spec(name):
    if name in ('CF','CC','CF_first','CC_first'):return name,()
    if name=='CG_first':return 'CC_first',('G_first',)
    if name.startswith('rnd'):
        return name.split('_')[0],((name.split('_')[0],) if name.endswith('_pair') else ())
    if name.startswith('FF'):return 'F',(('Fc',) if name.endswith('pair') else ())
    if name=='CP_unary':return 'P',()
    if name.startswith('CP'):
        return 'P',('Pc',)+(('R_all',) if name=='CP_all' else ('R_later',) if name=='CP' else ())
    assert name in ('CG','CH','CH_all')
    return 'CC',('G',)+(('R_all',) if name=='CH_all' else ('R_later',) if name=='CH' else ())


def check_reference(m,pages,layouts,folds,all_folds=False):
    S=m['S'];report={}
    for name,layout in layouts.items():
        rows=folds['methods'][name]
        single,keys=spec(name)
        U=[np.array([p['U'][single][i] for p in pages]) for i in range(len(layout))]
        I=[None if i==S else np.stack([sum(np.array(p['I'][k][i]) for k in keys) for p in pages])
           for i in range(len(layout))] if keys else None
        n=0;tie=0;worst=0.
        drops=folds['drop_pages'] if all_folds or name in ('CF','CC','CG','CH','CH_all') else [[]]
        for r,drop in enumerate(drops):
            ix=[j for j in range(len(pages)) if j not in drop]
            u=[x[ix].mean(0) for x in U]
            edge=None if I is None else [None if x is None else x[ix].mean(0) for x in I]
            val,ids=reference(m,u,edge)
            n+=1
            recorded=tuple(rows['leave_ids'][r])
            if r==0:assert signature(layout)==tuple(tuple(m['menu'][i][a]) for i,a in enumerate(recorded))
            actual=sum(a[j] for a,j in zip(u,recorded))
            if edge is not None:actual+=sum(row[j,recorded[S]] for row,j in zip(edge,recorded) if row is not None)
            err=max(abs(val-rows['leave_optimum'][r]),abs(val-actual))
            assert err<1e-9,(name,r,val,actual)
            if recorded!=ids:tie+=1
            worst=max(worst,err)
        report[name]=dict(tests=n,max_error=worst,equivalent_objective_different_paths=tie)
    return report


def signature(layout):
    return tuple(map(tuple,layout))


def reachable_orders(m,pages):
    S,menu,w,cap=(m[k] for k in ('S','menu','width','cap'))
    feasible=[];changed=[]
    for i,src in enumerate(menu):
        if i==S:continue
        amounts={0}
        for t,acts in enumerate(menu):
            if t not in (S,i):
                amounts={n+w[t]*sum(x) for x in acts for n in amounts if n+w[t]*sum(x)<=cap}
        for u,v in itertools.combinations(range(len(src)),2):
            if sum(src[u])!=sum(src[v]):continue
            diff=lambda z:z[v]-z[u]
            base=lambda t:np.mean([diff(p['U'][t][i]) for p in pages])
            cf,cc=base('CF'),base('CC')
            for j,center in enumerate(menu[S]):
                if cap-sum(center)*w[S]-sum(src[u])*w[i] not in amounts:continue
                edge=lambda k:np.mean([diff(np.asarray(p['I'][k][i])[:,j]) for p in pages])
                cg=cc+edge('G');ch=cg+edge('R_later');cha=cg+edge('R_all')
                gaps=np.array([cf,cc,cg,ch,cha])
                step=np.diff(gaps<0)
                feasible.append(step)
                if step[2]:changed.append(dict(i=i,actions=[src[u],src[v]],center=center,gaps=gaps.tolist()))
    return dict(n=len(feasible),changes=np.sum(feasible,axis=0).tolist(),changed_CG_CH=changed)


def compare_decisions(pages,folds):
    methods=folds['methods']
    delta={}
    for k,l in [('CC','CG'),('CG','CH'),('CH','CH_all'),('CP_pair','CP'),
                ('CP_pair','FF_pair'),('CC','CC_first')]:
        x,y=[np.asarray(methods[name]['leave_ids']) for name in (k,l)]
        moved=x!=y
        changed=moved.any(1)
        delta[k+'_to_'+l]=dict(full_changed=bool(changed[0]),omit1=int(changed[1:13].sum()),
              omit2=int(changed[13:].sum()),changes_by_source=moved.sum(0).tolist())
    # Reconstructed absolute budgets may go negative. Only the anchor is a measured KL here.
    base=np.asarray([np.mean(p['anchor_kl']) for p in pages])
    predicted={}
    for name in ('CC','CG','CH','CH_all'):
        p=base+np.asarray(methods[name]['page_cost'])
        predicted[name]=dict(mean=float(p.mean()),negative=int((p<0).sum()),
                             below_zero_excess=float(-np.minimum(p,0).mean()))
    raw=[p['audit'] for p in pages if p['audit'] is not None]
    fd=[(r,a['direct']) for a in raw for r in a['extra']['finite_later']]
    return dict(action=delta,anchor_KL=float(base.mean()),proxy_absolute=predicted,
       H_top_two={name:methods[name]['R_concentration'] for name in ('CH','CH_all')},
       audit_count=len(raw),K8_vs_K12_same_sign=sum(int(np.sign(a['direct']['R_later'])==
          np.sign(a['extra']['K12']['R_later'])) for a in raw),
       max_projection_bias=max(p['max_time_bias'] for p in pages),
       max_attention_error=max(max(p['attention_error']) for p in pages),
       directional=dict(n=len(fd),negative=sum(r['cosine']<0 for r,_ in fd if r['cosine'] is not None),
              median_norm_ratio=float(np.median([r['fd_norm']/r['h_norm'] for r,_ in fd if r['h_norm']])) if fd else None,
              matching_KL_sign=sum(int(np.sign(r['kl_at_plus'])==np.sign(v['R_later'])) for r,v in fd)))


def evaluate(root):
    d=Path(root)
    m=get(d/'meta.json')
    pages=[get(p) for p in sorted(d.glob('page*.json'))]
    layouts=get(d/'layouts.json')
    folds=get(d/'folds.json')
    t=get(d/'time.json')
    numeric=c9audit.read(d)
    audit=check_reference(m,pages,layouts,folds)
    names=['CF','CC','CG','CH','CH_all','CP_unary','CP_pair','CP','CP_all','FF_unary','FF_pair']
    extras={'C0':m['anchor'],**{k:r['layout'] for k,r in folds['asymmetry'].items() if r['layout'] is not None}}
    all_lo={**layouts,**extras}
    groups={}
    for k,v in all_lo.items():groups.setdefault(signature(v),[]).append(k)
    detail={}
    for k in ['C0']+names+list(extras)[1:]:
        x=all_lo[k]; val=folds['methods'].get(k)
        z=dict(different_from_C0=sum(p!=q for p,q in zip(x,m['anchor'])),
            K_higher=sum(a>b for a,b in x),V_higher=sum(b>a for a,b in x),
            K_amount=sum(w*a for w,(a,b) in zip(m['width'],x)),
            center=x[m['S']],aliases=groups[signature(x)])
        if val:
            z.update(leave1=val['omit1'],leave2=val['omit2'],concentration=val['cost_concentration'])
        detail[k]=z
    timings={}
    for packet in pages:
        for k,r in packet['times'].items():
            cur=timings.setdefault(k,dict(wall_s=0.,calls=0))
            for key in cur:cur[key]+=r[key]
    nf=sum(len(x) for x in m['menu'])
    nc=nf-len(m['menu'])+1
    for packet in pages:
        assert packet['times']['CF_single']['calls']==nf
        assert (packet['times']['CC_single']['calls']+packet['times']['center_columns']['calls']
                +packet['times']['anchor']['calls']==nc)
    assert sum(x['calls'] for x in timings.values())==t['forward_single']
    assert sum(p['reverse_calls'] for p in pages)==t['vjp']
    yr=[p['avg_tail'] for p in numeric['pages']]
    return dict(cap=m['cap'],page_count=len(pages),option_count=nf,conditional_points=nc,
                menu_counts={name:census(m,acc) for name,acc in {
                 'free':lambda a:True,'sym':lambda a:a[0]==a[1],
                 'K':lambda a:a[0]>=a[1],'V':lambda a:a[0]<=a[1]}.items()},
                per_method=detail,reference=audit,cross_checks=compare_decisions(pages,folds),
                same_sum_reachable=reachable_orders(m,pages),
                numerical=dict(tail_avg=float(np.mean(yr)),energy_dropped=numeric['lost_Fisher_fraction_unweighted_menu'],
                 comparisons=numeric['comparisons'],
                 checks=[x for x in numeric['pages'] if 'fixed_check' in x]),
                cost={k:v for k,v in t.items() if k!='artifacts'},stages=timings,
                raw_bytes=sum(f.stat().st_size for f in d.glob('*.json')))


def second(fit_src,dest):
    """Reconstruct second-step controls without developer outcomes. Check all lock identities."""
    import hashlib
    dest=Path(dest)
    if hashlib.sha256(Path(__file__).with_name('c9recal.py').read_bytes()).hexdigest()==get(dest/'plan.json')['sha']:
        import c9recal as impl
    else:
        import c9recal2 as impl
    record=impl.review(fit_src,dest)
    data=get(dest/'postlock_truth.json')
    truth={k:np.asarray([np.mean(page) for page in xs]) for k,xs in data['per_token'].items()}
    old=[get(f) for f in sorted(Path(fit_src).glob('page*.json'))]
    m=get(Path(fit_src)/'meta.json')
    folds=get(dest/'folds.json')
    layouts=get(dest/'layouts.json')
    for k,v in truth.items():
        assert abs(v.mean()-record['post_lock']['locked_means'][k])<1e-12
    keys=sorted(set(signature(lo) for lo in layouts.values()))
    assert all(sum(sum(a)*w for a,w in zip(lo,m['width']))==m['cap'] for lo in keys)
    chosen=folds['details']
    d1=[np.mean([p['U']['CC'][i] for p in old],axis=0) for i in range(len(m['menu']))]
    d2=[np.mean(np.asarray(t),axis=0) for t in get(dest/'source_costs.json')['CC2_by_source']]
    dF=[np.mean([p['U']['CF'][i] for p in old],axis=0) for i in range(len(m['menu']))]
    dM=[(a+b)/2 for a,b in zip(d1,d2)]
    dB=[(np.asarray(chosen['CC']['ids'][13:])[:,i,None]!=np.arange(len(a))[None]).sum(0)
        for i,a in enumerate(m['menu'])]
    independent={}
    for name,lo in layouts.items():
        if name=='C0':continue
        key,_,restriction=name.partition('_')
        accept={'':lambda k,v:True,'K':lambda k,v:k>=v,'V':lambda k,v:k<=v,
                'sym':lambda k,v:k==v}[restriction]
        u={'CC':d1,'CC2':d2,'CCbag':dB,'CCmix':dM,'CF':dF}[key]
        menu=[[a for a in r if accept(*a)] for r in m['menu']]
        um=[[cost for cost,act in zip(vals,r) if accept(*act)] for vals,r in zip(u,m['menu'])]
        score,ix=reference(dict(m,menu=menu),um)
        guess=[row[j] for row,j in zip(menu,ix)]
        assert lo==guess
        assert abs(score-chosen[name]['optimum'][0])<1e-10
        independent[name]=score
    record['checked_proxy_optima']=independent
    record['unique']=len(keys)
    d=truth['CC2']-truth['CC']
    summary={}
    for j in (1,2):
        omit=list(itertools.combinations(range(len(d)),j))
        values=[float(np.delete(d,t).mean()) for t in omit]
        summary[j]=dict(lo=min(values),hi=max(values),
                        reversals=[t for t,v in zip(omit,values) if v>0])
    record['fixed_layout_delete_only']=summary
    replay=folds['second_step_by_fold']
    record['reanchored_folds']=dict(observed=sum(a is not None for a in replay),
             changes=sum(a is not None and a!=replay[0] for a in replay))
    record['time']=get(dest/'time.json')['wall_s']
    record['pre_vs_observed']={}
    for k,base in [('CC','C0'),('CC2','CC')]:
        estimated=truth[base]+np.array(chosen[k]['cost_by_page'])
        actual=truth[k]
        record['pre_vs_observed'][k]=dict(approximate_mean=float(estimated.mean()),actual_mean=float(actual.mean()),
             mean_absolute_error=float(np.abs(actual-estimated).mean()),negative_predictions=int((estimated<0).sum()),
             same_sign=int((np.sign(estimated-truth[base])==np.sign(actual-truth[base])).sum()))
    repeated=dest.parent/'Recal'
    if repeated!=dest and (repeated/'cal11.json').is_file():
        observed=[]
        for j in range(12):
            a,b=[get(d/f'cal{j:02d}.json') for d in (repeated,dest)]
            assert all(a[k]==b[k] for k in ('src','index','orders','T','history','new_forwards'))
            delta=np.abs(np.asarray(a['per_token'])-np.asarray(b['per_token']))
            observed.append((a['new_forwards'],np.count_nonzero(delta),float(delta.max()),delta.size,
                             a['capture_teacher_s']+a['forward_s']))
        record['repeated_run']=dict(repeated=sum(z[0] for z in observed),unequal_positions=int(sum(z[1] for z in observed)),
                                    max_abs_delta=max(z[2] for z in observed),n_positions=sum(z[3] for z in observed),
                                    original_body_s=sum(z[4] for z in observed))
    return record


if __name__=='__main__':
    out={cap:evaluate(Path(sys.argv[1])/cap) for cap in ['c54','c45'] if (Path(sys.argv[1])/cap/'time.json').exists()}
    if len(sys.argv)>2:
        out['second']=second(Path(sys.argv[1])/'c54',sys.argv[2])
    print(json.dumps(out,allow_nan=False,indent=1))

