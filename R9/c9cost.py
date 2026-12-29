"""Offline SearchB trace audit; no model imports and no task answers.

python -B c9cost.py
Reads results/{SearchB,Fit,Recal2}; new CSV files are created, never overwritten.
"""
import csv
import hashlib
import itertools as it
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
MODES=('hash','prior','CF','CC','CG','CH','CH_all')
FRACS=(.25,.5,1.,2.)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                     separators=(',',':'),allow_nan=False).encode()).hexdigest()


def order_key(q):
    return identity(['CS/R9/2026-12-28',q])


def near(x,y):
    if not math.isclose(x,y,abs_tol=2e-11,rel_tol=2e-10):
        raise AssertionError((x,y))


def winner(records):
    return min(records,key=lambda x:(x['loss'],x['layout']))


def amount(m,x):
    return sum(w*sum(z) for w,z in zip(m['width'],x))


def distance(x,y):
    return sum(a!=b for a,b in zip(x,y))


def candidates(m,x,count):
    out=[]
    for pos in it.combinations(range(len(x)),count):
        options=[[a for a in m['menu'][i] if a!=x[i]] for i in pos]
        for row in it.product(*options):
            v=x.copy()
            for i,b in zip(pos,row):v[i]=b
            if amount(m,v)==m['cap']:out.append(v)
    return sorted(out,key=order_key)


def first_pool(m):
    cap=m['cap'];x=m['anchor']
    small=[]
    for opts in it.product(*m['menu'][12:15]):
        q=x[:12]+list(opts)
        if amount(m,q)==cap:small.append(q)
    candidates0=candidates(m,x,1)+candidates(m,x,2)
    if cap==54:candidates0+=small+candidates(m,x,3)[:32]
    dedup={identity(q):q for q in candidates0 if q!=x}
    return [x]+sorted(dedup.values(),key=order_key),sorted(map(identity,small))


def proxy(m,pages,layout):
    """Recompute page-mean risks with independent summation order."""
    S=m['S']
    acts=[x.index(a) for a,x in zip(layout,m['menu'])]
    v=acts[S]
    unary=lambda k:math.fsum(q['U'][k][i][a] for q in pages for i,a in enumerate(acts))/len(pages)
    pair=lambda k:math.fsum(q['I'][k][i][a][v] for q in pages for i,a in enumerate(acts) if i!=S)/len(pages)
    o={k:unary(k) for k in ('CF','CC','CC_first')}
    o.update({k:pair(k) for k in ('G','R_later','R_all')})
    o['prior']=math.fsum(r*(4**(-a)+4**(-b)) for r,(a,b) in zip(m['prior_risk'],layout))
    o['CG']=o['CC']+o['G'];o['CH']=o['CG']+o['R_later'];o['CH_all']=o['CG']+o['R_all']
    return o


def tally(pages):
    setup=sum(p['capture_and_generate_s'] for p in pages)
    out={}
    for method in ('CF','CC','CG','CH'):
        stages={'teacher_forced_and_generation'}
        if method=='CF':stages.add('CF_single')
        else:stages.update(['anchor','center_columns','CC_single'])
        if method in ('CG','CH'):stages.update(['center_geometry','exact_geometry_and_controls'])
        if method=='CH':stages.update(['projection_setup','vjp8_and_replay','H_grid'])
        items=[p['times'][s] for p in pages for s in sorted(stages)]
        out[method]=dict(wall=setup+math.fsum(r['wall_s'] for r in items),
                         gpu_span=math.fsum(r['cuda_span_s'] for r in items),
                         fwds=sum(r['calls'] for r in items),vjp=8*len(pages) if method=='CH' else 0)
    return out,setup


def existing(m,pages):
    """Only exact measured neighborhoods can replace a new validation call."""
    x=m['anchor'];bank={}
    for i,menu in enumerate(m['menu']):
        for j,act in enumerate(menu):
            y=x.copy();y[i]=act
            means=[float(np.mean(p['raw'][i]['CC_D'][j])) for p in pages]
            k=identity(y)
            if k in bank:
                for a,b in zip(means,bank[k]):near(a,b)
            bank[k]=means
    return bank


def verify(root,cap):
    d=root/'SearchB'/f'c{cap}'
    folder=root/'Fit'/f'c{cap}'
    env=read(root/'SearchB'/'env.json')
    assert env['script']==digest(ROOT/'search9b.py')
    assert env['protocol']==digest(ROOT/'CS_plan.zh.md') and env['math']==digest(ROOT/'c9math.py')
    assert env['core']==digest(ROOT/'core9.py') and env['split']==digest(ROOT/'split.json')
    assert env['base']==digest(ROOT/'cal0.json')
    m=read(folder/'meta.json')
    assert m['cap']==cap and m['count']==12
    m['prior_risk']=read(ROOT.parent/'R6'/'results'/'PriceFixB.json')['env']['policy']['measures']['joint']
    pages=[read(folder/f'page{i:02d}.json') for i in range(12)]
    ftime=read(folder/'time.json')
    for name,h in ftime['artifacts'].items():assert digest(folder/name)==h
    lock=read(d/'pool.lock.json');next_lock=read(d/'next.lock.json')
    stop=read(d/'search.lock.json');final=read(d/'final.json')
    assert lock['meta']==m and lock['utc']<=next_lock['utc']<=stop['utc']
    first,small=first_pool(m)
    assert lock['pool']==first and lock['small']==small and len(first)==final['first']
    scores=[proxy(m,pages,q) for q in first]
    assert len(scores)==len(lock['proxy'])
    for a,b in zip(scores,lock['proxy']):
        assert a.keys()==b.keys()
        for k in a:near(a[k],b[k])
    # Check pre-committed static objects independently from the pool.
    base=read(ROOT/'cal0.json')['B'][str(cap)]
    plans={'C0':base['joint_rate'],**{'old_'+k:v for k,v in base.items()},**read(folder/'layouts.json')}
    if cap==54:
        plans.update(K2V1=[[2,1]]*15,K1V2=[[1,2]]*15)
        for k,v in read(root/'Recal2'/'layouts.json').items():
            if k in plans:assert plans[k]==v
            plans[k]=v
    assert lock['static']==plans
    assert all(final['selected'][k]==v for k,v in plans.items())
    fees,capture=tally(pages)
    for method,price in fees.items():
        for key,amt in price.items():
            near(amt,lock['basis'][method][key]);near(amt,final['cost'][method][key])
    recs=[read(f) for f in sorted(d.glob('eval*.json'))]
    assert len(recs)==len(final['actual'])==len(final['order'])==sum(final[k] for k in ('first','recenter','post'))
    byid={}
    for i,z in enumerate(recs):
        k=z['identity'];assert k==identity(z['layout'])==final['order'][i] and k not in byid
        assert z['index']==i and len(z['values'])==12 and amount(m,z['layout'])==cap
        assert np.isfinite(z['values']).all() and z['elapsed']>=0 and z['gpu']>=0
        near(z['loss'],math.fsum(z['values'])/12);near(z['loss'],final['actual'][k])
        byid[k]=z
    rest_count=48 if cap==54 else 16
    head=recs[:len(first)]
    assert [v['layout'] for v in head]==first and all(v['phase']=='initial' for v in head)
    round_best=winner(head)
    assert round_best['identity']==next_lock['anchor']==final['best']
    y=round_best['layout']; old={v['identity'] for v in head}
    second=sorted(candidates(m,y,1)+candidates(m,y,2),key=order_key)
    more=[q for q in second if identity(q) not in old][:rest_count]
    assert more==next_lock['pool'] and len(more)==final['recenter']
    visits=len(first)+len(more);pre=recs[:visits]
    assert [r['layout'] for r in pre[len(first):]]==more and all(r['phase']=='recenter' for r in pre[len(first):])
    post=recs[visits:]
    assert all(z['phase']=='postlock' for z in post)
    assert {x['identity'] for x in post}==set(map(identity,plans.values()))-{v['identity'] for v in pre}
    assert stop['selected']['CS_best']==winner(pre)['layout']
    assert stop['selected']['CS_round1']==round_best['layout']
    if cap==54:
        assert stop['selected']['CS_small']==winner([byid[k] for k in small])['layout']
    assert all(final['selected'][k]==v for k,v in stop['selected'].items())
    assert all(k.startswith('CS_') for k in stop['selected'])
    assert all(final['curves'][k]==v for k,v in stop['curves'].items())
    bank=existing(m,pages)
    reused=set(byid)&set(bank)
    deltas=[abs(x-y) for k in reused for x,y in zip(bank[k],byid[k]['values'])]
    assert max(deltas)<1e-8,('Fit/SearchB changed same input',max(deltas))
    if cap==54:
        truth=read(root/'Recal2'/'postlock_truth.json')['per_token']
        for k,values in truth.items():
            raw=byid[identity(plans[k])]
            for a,b in zip(raw['values'],values):near(a,float(np.mean(b)))
    history=ftime['capture_calls']+ftime['teacher_greedy_steps']
    return dict(cap=cap,m=m,head=head,pre=pre,post=post,small=small,bank=bank,
                reused=reused,max_replay=max(deltas),fees=fees,final=final,stop=stop,
                capture=capture,setup=lock['prepare_s'],ranking=lock['ranking_s'],history=history,
                tracked=stop['utc']-lock['utc'],first_s=next_lock['utc']-lock['utc'],
                scores=scores,locked_scores=lock['proxy'],static=plans)

def order(z,k):
    if k=='direct':return z['pre']
    ids=range(1,len(z['head']))
    if k=='hash':return z['head']
    sorted1=sorted(ids,key=lambda j:(z['scores'][j][k],z['head'][j]['layout']))
    sorted2=sorted(ids,key=lambda j:(z['locked_scores'][j][k],z['head'][j]['layout']))
    if sorted1!=sorted2:
        # A final-bit tie is reported rather than silently changing the committed order.
        assert all(abs(z['scores'][i][k]-z['scores'][j][k])<=1e-11 for i,j in zip(sorted1,sorted2))
    return z['head'][:1]+[z['head'][j] for j in sorted2]


def trajectory(z,k):
    method='CH' if k=='CH_all' else k
    basis=z['fees'].get(method,dict(wall=z['setup'],gpu_span=0.,fwds=12,vjp=0))
    ranking=z['ranking'] if k not in ('direct','hash') else 0.
    secs=span=0.
    used=0;best=None
    rows=[]
    seq=order(z,k)
    possible={r['identity'] for r in seq}&set(z['bank'])
    reuse_all=k in ('CC','CG','CH','CH_all')
    for j,r in enumerate(seq,1):
        reuse=reuse_all and r['identity'] in possible
        if not reuse:
            used+=1;secs+=r['elapsed'];span+=r['gpu']
        if best is None or (r['loss'],r['layout'])<(best['loss'],best['layout']):best=r
        unit=dict(cap=z['cap'],mode=k,kind='measured_visit_prefix' if k=='direct' else 'replay_estimate',
             candidates=j,available=len(seq),phase=r['phase'],net_evals=used,reused=j-used,
             basis_s=basis['wall'],visits_s=secs,seconds=basis['wall']+secs,
             rank_proxy_s=ranking,plus_rank_s=basis['wall']+secs+ranking,
             gpu=basis['gpu_span']+span,calls=basis['fwds']+12*used,
             history_calls=z['history'],all_calls=basis['fwds']+12*used+z['history'],
             vjp=basis['vjp'],candidate=r['identity'],candidate_kl=r['loss'],
             best_id=best['identity'],best_kl=best['loss'])
        rows.append(unit)
    return rows


def choices(z,curves):
    points=[];mode_names=('seconds','gpu','calls','all_calls','plus_rank_s')
    base=z['fees']['CH']
    limit=dict(seconds=base['wall'],gpu=base['gpu_span'],calls=base['fwds'],
               all_calls=base['fwds']+z['history'],plus_rank_s=base['wall']+z['ranking'])
    checked=set()
    for metric in mode_names:
        for frac in FRACS:
            target=frac*limit[metric]
            for k,rows in curves.items():
                wins=[q for q in rows if q[metric]<=target]
                last=wins[-1] if wins else None
                protocol=k=='direct' and metric in ('seconds','calls','gpu')
                if protocol:
                    key=metric+'_'+str(frac)
                    if last:
                        rec=z['stop']['curves'][key];assert rec['n']==len(wins)
                        assert rec['id']==last['best_id']==identity(z['stop']['selected']['CS_'+key])
                        near(rec['loss'],last['best_kl']);near(rec['budget'],target);near(rec['spent'],last[metric])
                        checked.add(key)
                    else:assert key not in z['stop']['curves']
                points.append(dict(cap=z['cap'],axis=metric,fraction=frac,limit=target,mode=k,
                      kind='frozen_prefix' if protocol else ('accounting_only' if k=='direct' else 'replay_estimate'),
                      n=len(wins),available=len(rows),exhausted=int(len(wins)==len(rows)),
                      spent=last[metric] if last else None,best_id=last['best_id'] if last else None,
                      kl=last['best_kl'] if last else None,net_evals=last['net_evals'] if last else None,
                      all_calls=last['all_calls'] if last else None,vjp=last['vjp'] if last else None))
    assert checked==set(z['stop']['curves'])
    return points


def guided(z,curves):
    ret=[];keys=set()
    for k in MODES:
        orderrows=curves[k]
        points=set((2,5,9,17))
        points.update(1+math.ceil(q*(len(orderrows)-1)) for q in (.1,.2,.5,1.))
        for n in sorted(points):
            if n>len(orderrows):continue
            label=f'guide_{k}_{n}';keys.add(label)
            got=z['final']['curves'][label]
            q=orderrows[n-1]
            assert got['id']==q['best_id']==identity(z['final']['selected'][label])
            near(got['loss'],q['best_kl']);near(got['estimated_s'],q['seconds'])
            assert got['n']==n and got['net_evals']==q['net_evals']
            ret.append(dict(label=label,**q))
    assert set(z['final']['curves'])==keys|set(z['stop']['curves'])
    return ret


def summary(z,curves):
    pre,head,post=z['pre'],z['head'],z['post']
    charging=z['fees']['CH']
    data=[]
    for k,recs in curves.items():
        norm=recs[-1]
        hit=next(r for r in recs if r['best_id']==norm['best_id'])
        first=next((r for r in recs if r['best_id']==winner(head)['identity']),None)
        x=dict(cap=z['cap'],method=k,first=len(head),recenter=len(pre)-len(head),post=len(post),
                size_small=len(z['small']) if z['cap']==54 else None,
                verified_fit_layouts=len(z['reused']),verified_fit_max_kl_delta=z['max_replay'],
                ch_s=charging['wall'],ch_calls=charging['fwds'],ch_vjp=charging['vjp'],
                common_capture_generation_calls=z['history'],prepare_s=z['setup'],
                capture_fit_s=z['capture'],pool_score_all_s=z['ranking'],
                first_lock_span_s=z['first_s'],search_lock_span_s=z['tracked'],
                visit_measurement_s=sum(r['elapsed'] for r in pre),
                postlock_measurement_s=sum(r['elapsed'] for r in post),
                best_kl=norm['best_kl'],best_id=norm['best_id'],
                first_n_when_best=hit['candidates'],first_hits_guide_pool_best=first['candidates'] if first else None,
                calls_to_best=hit['calls'],all_calls_to_best=hit['all_calls'],vjp_to_best=hit['vjp'],
                wall_s_to_best=hit['seconds'],wall_plus_rank_s_to_best=hit['plus_rank_s'],
                net_at_best=hit['net_evals'],reuse_at_best=hit['reused'],
                rank_replay=int(k!='direct'))
        data.append(x)
    return data


def raw_rows(z):
    """One row per physical visit. Report which final labels share each measured layout."""
    labels={}
    for k,q in z['final']['selected'].items():
        labels.setdefault(identity(q),[]).append(k)
    head=z['head']
    methods={k:order(z,k) for k in MODES}
    costs={k:{v['identity']:j+1 for j,v in enumerate(records)} for k,records in methods.items()}
    rows=[]
    for v in z['pre']+z['post']:
        key=v['identity']
        data=dict(cap=z['cap'],index=v['index'],phase=v['phase'],id=key,
                  layout=' '.join(f'{a}/{b}' for a,b in v['layout']),
                  aliases=' '.join(sorted(labels.get(key,[]))),KL=v['loss'],
                  elapsed_s=v['elapsed'],gpu_span_s=v['gpu'],peak_bytes=v['peak'],
                  changed_sources=distance(v['layout'],z['m']['anchor']),
                  in_Fit_bank=int(key in z['bank']),small54=int(z['cap']==54 and key in z['small']))
        data.update({'rank_'+k:c.get(key) for k,c in costs.items()})
        for k in ('prior','CF','CC','CG','CH','CH_all','G','R_later','R_all'):
            data['proxy_'+k]=z['scores'][v['index']][k] if v['phase']=='initial' else None
        rows.append(data)
    return rows


def table(z):
    methods=('direct',)+MODES
    curves={k:trajectory(z,k) for k in methods}
    return dict(raw=raw_rows(z),prefixes=[v for key in methods for v in curves[key]],markers=guided(z,curves),
                budgets=choices(z,curves),summary=summary(z,curves))


def run(results=None,stem='c9cost'):
    root=Path(results) if results else ROOT/'results'
    both=[]
    for cap in (54,45):
        obj=verify(root,cap)
        both.append(table(obj))
        print('verified',cap,len(obj['head']),len(obj['pre']),len(obj['post']),
              'KL repeat',obj['max_replay'],'reused',len(obj['reused']))
    paths={name:ROOT/(stem+'_'+name+'.csv') for name in both[0]}
    if Path(stem).name!=stem or not stem.startswith('c9cost'):
        raise ValueError('Use a local c9cost* prefix')
    if any(path.exists() for path in paths.values()):
        raise FileExistsError('Reports already exist; choose a fresh c9cost prefix')
    for name,path in paths.items():
        rows=both[0][name]+both[1][name]
        with path.open('x',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print(path.name,len(rows),digest(path))


def audit_csv(results=None,stem='c9cost'):
    """Recheck every reported cell and print secondary, retrospective diagnostics."""
    root=Path(results) if results else ROOT/'results'
    summaries=[]
    for cap in (54,45):
        obj=verify(root,cap);report=table(obj);summaries.append(report)
        head=obj['head'];win=winner(head)
        assert sum(r['loss']==win['loss'] for r in head)==1 and win!=head[0]
        # With a fixed first anchor and uniform permutation after it, every other
        # charged point precedes the unique winner with probability one half.
        expected=obj['setup']+.5*(sum(r['elapsed'] for r in head)+win['elapsed']+head[0]['elapsed'])
        print('uniform-head expectation',cap,1+len(head)/2,expected)
        for a,b in [('CC','CG'),('CG','CH'),('CH','CH_all')]:
            v,w=[np.array([row['rank_'+key] for row in report['raw'] if row['phase']=='initial'])
                 for key in (a,b)]
            x,y=[[row['best_id'] for row in report['prefixes'] if row['mode']==key]
                 for key in (a,b)]
            inversions=int((((v[:,None]-v)*(w[:,None]-w))<0).sum()//2)
            print('rank movement, inversions, different prefix winner',cap,a,b,int((v!=w).sum()),
                  inversions,sum(i!=j for i,j in zip(x,y)))
        if cap==54:
            vals={name:np.array(next(r for r in obj['pre']+obj['post'] if r['layout']==obj['static'][name])['values'])
                  for name in ('CC','CC2_K','CC2')}
            q=read(root/'Recal2'/'source_costs.json')['CC2_by_source']
            m=obj['m']['menu']
            single=lambda i:np.array(q[i])[:,m[i].index(obj['static']['CC2'][i])]
            c,a,both=vals['CC'],vals['CC2_K'],vals['CC2']
            b=c+single(9);prediction=sum(single(i) for i in (3,5,14))
            within=a-c-prediction
            cross=both-a-b+c
            assert np.allclose(within+cross,both-b-prediction)
            for name,v in [('00',c),('10',a),('01',b),('11',both),('A-00',a-c),
                           ('11-A',both-a),('within-A',within),('AxB',cross)]:
                print('four cells',name,float(v.mean()),'below zero',int((v<0).sum()))
    for name in summaries[0]:
        rows=summaries[0][name]+summaries[1][name]
        with (ROOT/(stem+'_'+name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            got=list(csv.DictReader(f))
        assert len(got)==len(rows)
        for a,b in zip(got,rows):
            assert a=={k:'' if v is None else str(v) for k,v in b.items()}
        print('verified CSV',name,len(rows))


if __name__=='__main__':
    if sys.argv[1:2]==['--verify']:audit_csv(*sys.argv[2:])
    else:run(*sys.argv[1:])
