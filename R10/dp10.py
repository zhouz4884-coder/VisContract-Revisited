"""R10 CPU-only precision allocation. No dataset discovery or model initialization."""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import hashlib
import itertools
import json
import math
import os
import stat
import numpy as np

ACTIONS = tuple(itertools.product(range(1, 6), repeat=2))
ROOT = Path(__file__).absolute().parent
EPS = 1e-10


def _plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))


def canonical(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,ensure_ascii=False,
                      separators=(',',':'),default=_plain).encode('utf8')


def sha(x):
    return hashlib.sha256(x).hexdigest()


def _integer(x):
    if isinstance(x,(bool,np.bool_)) or not np.isfinite(x) or x!=int(x):
        raise ValueError(('not integral',x))
    return int(x)


def aslayout(layout):
    x=[[_integer(k),_integer(v)] for k,v in layout]
    if not x or any(tuple(a) not in ACTIONS for a in x):raise ValueError('invalid layout')
    return x


def h(layout):
    return sha(canonical(aslayout(layout)))


def pair_id(x,y):
    return sha((''.join(sorted((x,y)))).encode('ascii'))


def _digest_ok(k):
    return isinstance(k,str) and len(k)==64 and all(c in '0123456789abcdef' for c in k)


def _costs(width,prices=None):
    widths=[_integer(x) for x in width]
    if not widths or min(widths)<1:raise ValueError('nonpositive price')
    if prices is None:return [[w*(k+v) for k,v in ACTIONS] for w in widths]
    c=[[_integer(k) for k in row] for row in prices]
    if len(c)!=len(widths) or any(len(r)!=25 or min(r)<0 for r in c):
        raise ValueError('invalid exact-price array')
    return c


def _table(risk,n):
    a=np.asarray(risk,dtype=np.float64)
    if a.shape!=(n,25) or not np.isfinite(a).all():raise ValueError(('risk shape',a.shape,n))
    return a


def solve(width,cap,risk,floor=(),kfirst=False,prices=None):
    """Return the two best distinct paths at the EXACT price. Forward FP64 additions.

    A prefix with a given price can be extended by exactly the same suffixes as
    each of its competitors. Keep its two best paths, without merging ties.
    """
    costs=_costs(width,prices)
    n=len(costs);cap=_integer(cap)
    table=_table(risk,n).tolist()
    floor=set(map(_integer,floor))
    if not floor.issubset(range(n)):raise ValueError('out-of-range floor')
    order=sorted(range(25),key=lambda j:(-ACTIONS[j][0],ACTIONS[j][1])) if kfirst else list(range(25))
    opts=[]
    for i in range(n):
        # Within one independent row and one price the third action cannot be
        # part of one of the two best paths, even under exact ties.
        grouped=defaultdict(list)
        for ordinal,j in enumerate(order):
            if i not in floor or ACTIONS[j][0]>=2:
                grouped[costs[i][j]].append((table[i][j],ordinal))
        opts.append([(p,a,o) for p,ll in grouped.items() for a,o in sorted(ll)[:2]])
    low=[0]*(n+1);high=low.copy()
    for i in reversed(range(n)):
        low[i]=low[i+1]+min(x[0] for x in opts[i])
        high[i]=high[i+1]+max(x[0] for x in opts[i])
    state={0:[(0.,b'')]}
    for i,actions in enumerate(opts):
        nxt={}
        minuse,maxuse=cap-high[i+1],cap-low[i+1]
        for fee,val,ordinal in actions:
            suffix=bytes([ordinal])
            for total,prefixes in state.items():
                use=total+fee
                if use<minuse or use>maxuse:continue
                target=nxt.get(use)
                if target is None:target=nxt[use]=[]
                for prev,seq in prefixes:
                    elem=(prev+val,seq+suffix)
                    if not target:target.append(elem)
                    elif elem<target[0]:target[:]=[elem,target[0]]
                    elif len(target)==1:target.append(elem)
                    elif elem<target[1]:target[1]=elem
        state=nxt
    if cap not in state:raise ValueError('infeasible exact capacity')
    def decode(z):
        out=[list(ACTIONS[order[j]]) for j in z]
        assert len(out)==n and sum(costs[s][order[j]] for s,j in enumerate(z))==cap
        return out
    best=state[cap]
    a=decode(best[0][1]);b=decode(best[1][1]) if len(best)>1 else None
    return dict(layout=a,score=best[0][0],runner=b,second=best[1][0] if b else None,
                gap=best[1][0]-best[0][0] if b else None)


def _rate(width,rate):
    u=2*float(rate)*sum(width)
    if not math.isfinite(u) or int(u)!=u:raise ValueError('infeasible fractional capacity')
    return int(u)


def initial(tag,codec,rate,width,glob,joint,prices=None,cap=None):
    if tag in ('Q','Qwen','Qwen2.5-VL-7B'):return {}
    if tag not in ('B','E','N','M'):raise ValueError('unknown checkpoint')
    cap=_rate(width,rate) if cap is None else _integer(cap)
    def run(floor=(),kfirst=False):
        return solve(width,cap,joint,floor,kfirst,prices)['layout']
    return dict(J=run(),F=run(glob),J_K=run(kfirst=True))


def spec(tag,codec,rate,width,glob,owner,joint,prices=None,cap=None):
    if tag in ('Qwen','Qwen2.5-VL-7B'):tag='Q'
    if codec not in ('rot','rtn') or tag not in ('B','E','N','M','Q'):
        raise ValueError('unknown tag/codec')
    if (codec=='rtn' and (tag not in ('B','M') or rate not in (1.5,2))) or (
            codec=='rot' and rate not in (1.25,1.5)):
        raise ValueError('off-protocol tag/codec/rate')
    w=[_integer(i) for i in width]
    g=sorted(_integer(i) for i in glob)
    o=[_integer(i) for i in owner]
    if not g or len(set(g))!=len(g) or not set(g)<=set(o) or set(o)!=set(range(len(w))):
        raise ValueError('inconsistent physical source mapping')
    if tag=='Q' and (o!=list(range(len(w))) or g!=o):
        raise ValueError('Qwen requires independent, global sources')
    if prices is not None and cap is None:raise ValueError('explicit price table requires exact cap')
    cap=_rate(w,rate) if cap is None else _integer(cap)
    fees=_costs(w,prices)
    if tag=='Q' and joint is not None:raise ValueError('Qwen has no R8 joint_rate table')
    risk=None if tag=='Q' else _table(joint,len(w)).tolist()
    rules=['RTN','SHIFT'] if codec=='rtn' else ['LS','IP']
    return dict(tag=tag,codec=codec,rate=float(rate),width=w,glob=g,owner=o,joint=risk,prices=fees,cap=cap,rules=rules)


def paid(meta,layout):
    if len(layout)!=len(meta['width']):raise ValueError('wrong number of sources')
    return sum(meta['prices'][i][ACTIONS.index(tuple(a))] for i,a in enumerate(aslayout(layout)))


def _moves(meta,x):
    """Each neighbor swaps within one source or transfers across two distinct sources."""
    prices=meta['prices']; x=aslayout(x)
    if paid(meta,x)!=meta['cap']:raise ValueError('wrong anchor price')
    give=defaultdict(list);take=defaultdict(list)
    for i,pair in enumerate(x):
        k,v=pair
        price=lambda x:prices[i][ACTIONS.index(tuple(x))]
        for d in (-1,1):
            swap=[k+d,v-d]
            if tuple(swap) in ACTIONS and price(swap)==price(pair):
                q=x.copy();q[i]=swap
                yield q
        for side,step in itertools.product((0,1),(-2,-1,1,2)):
            b=pair.copy();b[side]+=step
            if tuple(b) not in ACTIONS:continue
            delta=price(b)-price(pair)
            if step<0 and delta<0:give[-delta].append((i,b))
            if step>0 and delta>0:take[delta].append((i,b))
    for paid_amount in sorted(give.keys() & take.keys()):
        for (i,a),(j,b) in itertools.product(give[paid_amount],take[paid_amount]):
            if i==j:continue
            q=x.copy();q[i]=a;q[j]=b
            yield q


def neighbors(meta,layout):
    pool={h(v):v for v in _moves(meta,layout)}
    return dict(sorted(pool.items()))


def qwen_swap(meta,layout):
    """Receive at the earliest K1, pay from the last different source, V first."""
    if meta['tag']!='Q':raise ValueError('Qwen only')
    n=len(layout)
    for recv,(k,v) in enumerate(layout):
        if k!=1:continue
        for donor in reversed(range(n)):
            if donor==recv:continue
            for side in (1,0):
                for gain,loss in itertools.product((1,2),repeat=2):
                    if layout[donor][side]-loss<1:continue
                    plan=[list(a) for a in layout]
                    plan[recv][0]+=gain;plan[donor][side]-=loss
                    if paid(meta,plan)==meta['cap']:return plan
    return None


def _simple(meta):
    n=len(meta['width']);rate=meta['rate']
    if rate==1.25:
        # The scaled primary objective is integer-valued. Its coefficient
        # dominates the full possible range of the secondary objective.
        factor=1+4*sum(meta['width'])
        c=[[w*((2*(k+v)-5)**2*factor+abs(k-v)) for k,v in ACTIONS]for w in meta['width']]
        z=solve(meta['width'],meta['cap'],c,kfirst=True,prices=meta['prices'])
        return {'spread':z['layout']}
    if rate==1.5:return {k:[list(v) for _ in range(n)] for k,v in [('K2V1',(2,1)),('K1V2',(1,2))]}
    return {'K2V2':[[2,2] for _ in range(n)]}


def _normalize_seen(seen):
    def items(x):
        if isinstance(x,dict):return x
        return {k:['R9'] for k in x}
    if isinstance(seen,dict) and ('layouts' in seen or 'pairs' in seen):
        old=items(seen.get('layouts',{}));pairs=items(seen.get('pairs',{}))
    else:old,pairs=items(seen),{}
    if not all(_digest_ok(x) for x in list(old)+list(pairs)):raise ValueError('bad legacy digest')
    return old,pairs


def make_pool(meta,base,seen):
    old,blocked=_normalize_seen(seen)
    anchor_keys=('CF_LS','CF_IP') if meta['tag']=='Q' else ('J','F')
    anchors={h(base[k]):base[k] for k in anchor_keys}
    original={h(v):v for v in base.values()}
    graph={x:neighbors(meta,y) for x,y in anchors.items()}
    extra={k:v for adj in graph.values() for k,v in adj.items() if k not in original}
    extra={k:extra[k] for k in sorted(extra)[:64]}
    pool=dict(sorted({**original,**extra}.items()))
    edges={}
    for x,adj in graph.items():
        for y in extra:
            if y not in adj:continue
            a,b=(y,x) if y in anchors and y<x else (x,y)
            pid=pair_id(a,b)
            edges[pid]=dict(id=pid,a=a,b=b,old_a=old.get(a,[]),old_b=old.get(b,[]),
                old_pair=blocked.get(pid,[]),
                changed=[i for i,(u,v) in enumerate(zip(pool[a],pool[b])) if u!=v])
    pairs=[];log=[];used=set()
    for pid,edge in sorted(edges.items()):
        if pid in blocked:status='old_pair'
        elif edge['b'] in used:status='duplicate_neighbor'
        elif len(pairs)>=12:status='after_12'
        else:
            status='selected'
            pairs.append(edge);used.add(edge['b'])
        log.append(dict(**edge,status=status))
    endpts={key:pool[key] for key in sorted({v[k] for v in pairs for k in ('a','b')})}
    return dict(pool=pool,extras=list(extra),pool_anchors=anchor_keys,pairs=pairs,endpoints=endpts,
                edge_log=log,legacy_seen={k:old[k] for k in pool if k in old},
                legacy_digest=sha(canonical(dict(layouts=old,pairs=blocked))),
                original_count=len(original),adj_count={x:len(v) for x,v in graph.items()})


def _curve(x,meta):
    arr=np.asarray(x,dtype=np.float64)
    if arr.shape!=(12,len(meta['width']),25) or not np.isfinite(arr).all():
        raise ValueError(('expected [12,S,25] finite costs',arr.shape))
    return arr


def _main(meta,risk,floor=(),kfirst=False):
    return solve(meta['width'],meta['cap'],risk,floor=floor,kfirst=kfirst,prices=meta['prices'])


def deletes(meta,costs,chosen,receivers):
    """Fixed CF design. Recompute actual page means on retained rows, no subtraction."""
    out={}
    for size in (1,2):
        tests=[]
        for removed in itertools.combinations(range(12),size):
            rows=np.delete(costs,removed,axis=0).mean(0,dtype=np.float64)
            alt=_main(meta,rows);choice=alt['layout']
            old=sum(r[ACTIONS.index(tuple(a))] for r,a in zip(rows,chosen))
            changed=[s for s,(a,b) in enumerate(zip(chosen,choice)) if a!=b]
            receivers_changed=[s for s in changed if s in receivers]
            tests.append(dict(drop=list(removed),layout=choice,sha=h(choice),changed=changed,
                      receivers_changed=receivers_changed,score=alt['score'],gap=alt['gap'],
                      original_minus_reopt=float(old-alt['score'])))
        out[str(size)]=dict(folds=tests,total=len(tests),changes=sum(bool(x['changed']) for x in tests),
            unique=len(set(x['sha'] for x in tests)),max_sources=max(len(x['changed']) for x in tests),
            receiver_changes=sum(bool(x['receivers_changed'])for x in tests),
            worst=max(tests,key=lambda x:x['original_minus_reopt'])['drop'],
            worst_excess=max(x['original_minus_reopt'] for x in tests))
    return out


def make(meta,cf,cc=None,seen=None):
    """Build B1 solutions and the B3 action-pair roster. Inputs contain CAL12 only."""
    meta=json.loads(canonical(meta))
    cc={} if cc is None else cc
    cf={} if cf is None else cf
    tag,codec,rate=meta['tag'],meta['codec'],meta['rate']
    main=tag!='Q' and codec=='rot'
    req_cf=set(meta['rules']) if rate!=2 else set()
    if main:req_cf.add('CONST12')
    req_cc={'LS','IP'} if main and rate==1.25 else set()
    if set(cf)!=req_cf or set(cc)!=req_cc:
        raise ValueError(('required CF/CC keys',sorted(req_cf),sorted(req_cc),sorted(cf),sorted(cc)))
    layouts=initial(tag,codec,rate,meta['width'],meta['glob'],meta['joint'],meta['prices'],meta['cap'])
    sol={};folds={};provenance={}
    R=[]
    if layouts:
        R=[s for s in meta['glob'] if layouts['J'][s][0]==1 and layouts['F'][s][0]>=2]
        sol['J']=_main(meta,meta['joint']);sol['F']=_main(meta,meta['joint'],meta['glob'])
        sol['J_K']=_main(meta,meta['joint'],kfirst=True)
    for name,raw in [('CF',cf),('CC',cc)]:
        data={g:_curve(x,meta) for g,x in raw.items()}
        if name=='CF' and len(data)>1:
            loc=[i for i in range(len(meta['width'])) if i not in meta['glob']]
            for x in data.values():
                if not np.array_equal(next(iter(data.values()))[:,loc],x[:,loc]):
                    raise ValueError('CF non-global action table changed across read policies')
        for g,pages in sorted(data.items()):
            label=name+'_'+g
            rawmean=pages.mean(0,dtype=np.float64)
            primary=_main(meta,rawmean)
            alternate=_main(meta,rawmean,kfirst=True)
            z=primary['layout']
            primary.update(kfirst=alternate['layout'],kfirst_changes=alternate['layout']!=z)
            if 'J' in layouts:
                ix=[ACTIONS.index(tuple(x))for x in layouts['J']]
                offset=rawmean[np.arange(len(ix)),ix]
                translated=_main(meta,rawmean-offset[:,None])
                delta=translated['score']+float(offset.sum())-primary['score']
                primary.update(relative_J_layout=translated['layout'],translation_error=delta,
                               translation_same=z==translated['layout'])
                if abs(delta)>1.e-9:raise ArithmeticError('translated objective changed')
            layouts[label]=z;sol[label]=primary
            provenance[label]=sha(canonical(pages))
            if name=='CF':folds[label]=deletes(meta,pages,z,R)
    roster=make_pool(meta,layouts,_seen_index(tag) if seen is None else seen)
    layouts.update(_simple(meta))
    if tag=='Q':
        if rate==1.25:swap=qwen_swap(meta,layouts['CF_LS'])
        else:swap=layouts['K2V1']
        if swap is not None:layouts['Q_swap']=swap
    if not all(paid(meta,x)==meta['cap'] for x in layouts.values()):
        raise ValueError('Non-equal total, including mandatory simple control')
    return dict(meta=meta,layouts=layouts,solutions=sol,folds=folds,receivers=R,
                costs_sha=provenance,**roster)


def _safe_dir(folder,create=False):
    """Only explicit R10 descendants. No globbing or recursive discovery."""
    raw=Path(folder)
    if '..' in raw.parts:raise ValueError('no traversal')
    target=raw.absolute()
    try:target.relative_to(ROOT)
    except ValueError:raise ValueError('lock path must be in the R10 working tree')
    for path in list(target.parents)[::-1]+[target]:
        try:mode=path.lstat()
        except FileNotFoundError:
            if not create or path==ROOT or ROOT not in path.parents:raise
            path.mkdir()
            mode=path.lstat()
        if not stat.S_ISDIR(mode.st_mode) or getattr(mode,'st_file_attributes',0)&1024:
            raise ValueError('non-directory or reparse path')
    if target.resolve(strict=True)!=target:raise ValueError('unsafe directory')
    return target


def _read(path):
    mode=path.lstat()
    if not stat.S_ISREG(mode.st_mode) or getattr(mode,'st_file_attributes',0)&1024:
        raise ValueError('not a regular file')
    if path.resolve(strict=True)!=path:raise ValueError('redirected file path')
    return path.read_bytes()


def _script_sha():
    _safe_dir(ROOT)
    return sha(_read(ROOT/'dp10.py'))


def _seen_index(tag):
    """Historic action-pair digests only. Never open R9 inputs in predictive jobs."""
    if tag in ('Qwen','Qwen2.5-VL-7B'):tag='Q'
    _safe_dir(ROOT)
    data=_read(ROOT/'dp10_seen.json')
    if sha(data)!='680273ab88adbf01357e35cbb6a84ff88edf40c09dba6051e486a4186c1fe981':
        raise ValueError('R9 digest allowlist not identical')
    return json.loads(data)['seen'][tag]


seen=_seen_index


def _write(path,record):
    data=canonical(record)+b'\n'
    with path.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if _read(path)!=data:raise IOError('round-trip bytes mismatch')


def _clock():
    return datetime.now(timezone.utc).isoformat()


def _list12(x):
    a=np.asarray(x,dtype=np.float64)
    if a.shape!=(12,) or not np.isfinite(a).all():raise ValueError('expect 12 finite page risks')
    return a.tolist()


def _risk(k1,local,plan):
    meta=plan['meta'];ep=plan['endpoints']
    if set(local)!=set(meta['rules']):raise ValueError('local read policies')
    if any(set(items)!=set(ep) for items in local.values()):raise ValueError('B3 endpoints mismatch')
    rows={}
    for g,items in local.items():
        rows[g]={}
        for key,vals in items.items():
            if set(vals)!={'alpha','mse','mass','out'}:raise ValueError('need alpha/mse/mass/out')
            x={k:_list12(v) for k,v in vals.items()}
            if min(min(v) for v in x.values())<-1e-12:raise ValueError('negative proxy')
            x['k1']=[k1[key]]*12
            rows[g][key]=x
    return rows


def _k1(meta,x):
    glob=meta['glob'];w=meta['width']
    return sum(w[i] for i in glob if x[i][0]==1)/sum(w[i] for i in glob)


def _sign(v):
    return 0 if abs(v)<=EPS else (1 if v>0 else -1)


def _pred(plan,rows,metrics):
    orders=plan['meta']['rules']
    res={}
    for pair in plan['pairs']:
        a,b=pair['a'],pair['b']
        row={}
        for key in metrics:
            deltas={}
            for g in orders:
                xa,xb=rows[g][a][key],rows[g][b][key]
                pa,pb=math.fsum(xa)/12,math.fsum(xb)/12
                delta=pa-pb
                choice=b if _sign(delta)>0 else a if _sign(delta)<0 else min(a,b)
                deltas[g]=dict(a=pa,b=pb,delta=delta,sign=_sign(delta),choice=choice)
            interaction=deltas[orders[0]]['delta']-deltas[orders[1]]['delta']
            row[key]=dict(**deltas,I=interaction,sign=_sign(interaction))
        res[pair['id']]=row
    return res


def _expected(plan):
    meta=plan['meta']
    out={}
    for pair in plan['pairs']:
        changed=pair['changed']
        g=[s for s in changed if s in meta['glob']]
        x,y=[plan['endpoints'][pair[k]] for k in ('a','b')]
        values=['local risk may miss propagated query shifts or changes in nonvisual history',
                'small KL differences need not change greedy answers']
        if not g:values.append('unchanged global actions imply tied fixed-query local risks')
        elif all(x[i][0]==y[i][0] for i in g):
            values.append('unchanged global K gives tied K-only and partition risks')
        if meta['codec']=='rtn':values.append('score translation leaves K unchanged: MSE interaction tied')
        out[pair['id']]=values
    return out


def lock_local(folder,plan,local,cal_ids,protocol_sha):
    if not _digest_ok(protocol_sha):raise ValueError('invalid protocol digest')
    if len(cal_ids)!=12 or len({sha(canonical(q)) for q in cal_ids})!=12:
        raise ValueError('require distinct CAL12 identities')
    if any(isinstance(v,dict) and set(v)&{'answers','answer','labels','label','gold','score','U'}
           for v in cal_ids):raise ValueError('CAL identity contains task outcome')
    if any(h(lo)!=k for k,lo in plan['pool'].items()):raise ValueError('pool digest changed')
    if not all(k in plan['pool'] and plan['pool'][k]==v for k,v in plan['endpoints'].items()):
        raise ValueError('unregistered endpoint')
    rows=_risk({k:_k1(plan['meta'],v) for k,v in plan['endpoints'].items()},local,plan)
    preds=_pred(plan,rows,['alpha','mse','mass','out','k1'])
    frozen=dict(stage='B3_local',utc=_clock(),script=_script_sha(),protocol=protocol_sha,
             source=cal_ids,plan=plan,risks=rows,predictions=preds,zero=EPS,
             tie='minimum SHA-256 in the 1e-10 prediction dead band',
             expected_failure=_expected(plan))
    path=_safe_dir(folder,True)/'predictions.lock.json'
    _write(path,frozen)
    return frozen


def read_local(folder):
    d=_safe_dir(folder)
    data=_read(d/'predictions.lock.json')
    rec=json.loads(data)
    if rec['stage']!='B3_local' or rec['script']!=_script_sha():
        raise ValueError('local lock/script mismatch')
    if rec['predictions']!=_pred(rec['plan'],rec['risks'],['alpha','mse','mass','out','k1']):
        raise ValueError('local lock prediction mismatch')
    return rec


def _select(plan,kl):
    rules=plan['meta']['rules'];keys=set(plan['pool'])
    if set(kl)!=set(rules) or any(set(row)!=keys for row in kl.values()):
        raise ValueError('both exact-KL conditions must use the whole identical pool')
    rows={g:{k:_list12(a) for k,a in vals.items()}for g,vals in kl.items()}
    if any(min(v)<-1.e-9 for cond in rows.values() for v in cond.values()):
        raise ValueError('negative KL input')
    selected={};summary={}
    for g in rules:
        ordered=sorted((math.fsum(row)/12,key) for key,row in rows[g].items())
        selected['POOL_'+g]=plan['pool'][ordered[0][1]]
        summary[g]=dict(count=len(ordered),sha=ordered[0][1],risk=ordered[0][0],
             runner=ordered[1][1] if len(ordered)>1 else None,
             gap=ordered[1][0]-ordered[0][0] if len(ordered)>1 else None)
    risks={g:{k:{'kl':v} for k,v in rows[g].items()} for g in rules}
    return rows,selected,summary,_pred(plan,risks,['kl'])


def _deploy(plan,pooled):
    meta=plan['meta'];rot=meta['codec']=='rot';tag=meta['tag'];rate=meta['rate']
    rules=meta['rules'];layouts=dict(plan['layouts'],**pooled)
    requests=[]
    def add(name,gs):
        for g in gs:
            lo=layouts[name]
            requests.append(dict(name=name,rule=g,sha=h(lo),layout=lo))
    if rot and tag!='Q':
        for name in ('J','F','CF_LS','CF_IP','CF_CONST12'):
            add(name,('LS','IP','CONST12'))
        for name in ('CC_LS','CC_IP','POOL_LS','POOL_IP'):
            if name in layouts:add(name,rules)
        for name in ('spread','K2V1','K1V2'):
            if name in layouts:add(name,rules)
        if rate==1.25:
            for src in ('CF_LS','CF_IP'):
                for f in plan['folds'][src]['1']['folds']:
                    alias=src+'_loo'+str(f['drop'][0]).zfill(2)
                    layouts[alias]=f['layout'];add(alias,['IP'])
    elif not rot:
        for name in ('J','F','K2V2','CF_RTN','CF_SHIFT','POOL_RTN','POOL_SHIFT'):
            if name in layouts:add(name,rules)
    else:
        for name in ('CF_LS','CF_IP','Q_swap','K2V1','POOL_LS','POOL_IP'):
            if name in layouts:add(name,rules)
        for name in ('CF_LS','CF_IP'):add(name,['CONST12'])
    for i,pair in enumerate(plan['pairs']):
        for side in ('a','b'):
            alias='B3_'+str(i).zfill(2)+'_'+side
            layouts[alias]=plan['endpoints'][pair[side]]
            add(alias,rules)
    unique={}
    for x in requests:
        if paid(meta,x['layout'])!=meta['cap']:raise ValueError('unequal paid amount')
        group=unique.setdefault((x['sha'],x['rule']),dict(**x,aliases=[]))
        group['aliases'].append(x['name'])
    return dict(layouts=layouts,deploy=list(unique.values()),deploy_all=requests)


def lock_pool(folder,kl):
    f=read_local(folder)
    d=_safe_dir(folder)
    p=f['plan']
    rows,sel,summary,preds=_select(p,kl)
    final={k:dict(v,**preds[k]) for k,v in f['predictions'].items()}
    out=dict(stage='B1_pool',utc=_clock(),script=f['script'],protocol=f['protocol'],
             local_sha=sha(_read(d/'predictions.lock.json')),cal_ids=f['source'],meta=p['meta'],
             kl=rows,summary=summary,predictions=final,pairs=p['pairs'],**_deploy(p,sel))
    _write(d/'pool.lock.json',out)
    return out


def load(folder):
    d=_safe_dir(folder)
    f=read_local(folder);p=f['plan']
    record=json.loads(_read(d/'pool.lock.json'))
    if (record['stage']!='B1_pool' or record['local_sha']!=sha(_read(d/'predictions.lock.json'))
       or record['script']!=f['script'] or record['protocol']!=f['protocol']
       or record['cal_ids']!=f['source'] or record['meta']!=p['meta'] or record['pairs']!=p['pairs']):
        raise ValueError('second lock provenance mismatch')
    _,sel,summary,preds=_select(p,record['kl'])
    if (record['predictions']!={k:dict(v,**preds[k]) for k,v in f['predictions'].items()}
        or record['summary']!=summary or any(record[k]!=v for k,v in _deploy(p,sel).items())):
        raise ValueError('second lock decision mismatch')
    return record



