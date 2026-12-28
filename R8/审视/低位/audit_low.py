"""CPU-only re-evaluation of already stored probe projections. No new model calls.
Run python -I -B audit_low.py B (or explicit B E N M when complete)."""
from pathlib import Path
from collections import Counter
from itertools import combinations,product
import sys,json,numpy as np,hashlib,csv
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import low_plan as lp
opts=list(product(range(1,6),repeat=2))
assert opts==list(lp.options)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def content(o):return hashlib.sha256((json.dumps(o,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
def dist(a,b,width):
    x=np.abs(np.asarray(a)-np.asarray(b))
    return [int(x.any(1).sum()),float(x.sum(1)@width/(8*sum(width)))]
def askey(plan):return tuple(tuple(z)for z in plan)
def loader(tag):
    base=ROOT/'results'
    d=json.loads((base/f'Low{tag}.json').read_bytes())
    old=json.loads((ROOT.parent/'R6'/'results'/f"Price{'Fix'if tag=='B' else ''}{tag}.json").read_bytes())
    env=d['env']
    assert old['attestation']['env']==content(old['env'])==env['fit']['origin']
    assert content(env)==d['attestation']['env']
    assert len(d['items'])==len(d['attestation']['items'])==96
    assert all(content(x)==h for x,h in zip(d['items'],d['attestation']['items']))
    assert env['script']==sha(ROOT/'low8.py')
    for name,h in env['deps'].items():
        path=ROOT/name
        if not path.exists():path=ROOT/'Doc_dialog'/name
        assert sha(path)==h,(tag,name)
    assert env['prior']==old['env']['prior']
    assert all((x['src'],x['qid'])==(y['src'],y['qid'])for x,y in zip(old['env']['cal'],env['fit']['cal']))
    assert len({x['src']for x in d['items']})==96
    assert not {x['src']for x in d['items']}&{x['src']for x in env['fit']['cal']}
    assert len({x['src']for x in env['fit']['cal']})==12
    return d,old['env']
def exact_dp(table,width):
    c=4*sum(width)
    dp=np.full(c+1,np.inf)
    dp[0]=0.
    for row,w in zip(table,width):
        nxt=np.full_like(dp,np.inf)
        for pair,loss in zip(opts,row):
            cost=w*sum(pair)
            nxt[cost:]=np.minimum(nxt[cost:],dp[:-cost]+loss)
        dp=nxt
    return float(dp[-1]),float(dp.min())
def loss(table,plan):return float(sum(row[opts.index(tuple(z))]for row,z in zip(table,plan)))
def stability(plans,base,width):
    differences=[dist(z,base,width)for z in plans]
    return dict(n=len(plans),same=sum(z==base for z in plans),unique=len(set(map(askey,plans))),
       moved=float(np.mean([d[1]for d in differences])),max_moved=float(max(d[1]for d in differences)),
       shared_local=dict(Counter(str(tuple(z[-2])) for z in plans)),shared_global=dict(Counter(str(tuple(z[-1]))for z in plans)),
       retain=np.mean(np.all(np.array(plans)==np.array(base),axis=-1),axis=0).tolist())
def audit(tag):
    d,old=loader(tag)
    env=d['env']; fit=env['fit']; md=env['prior']
    cal=fit["cal"]
    price=md['price']; width=np.array(price)//min(price)
    n=len(price); owners=np.array(md["owner"])
    assert np.array_equal(width*min(price),price)
    assert np.array_equal(owners[:n],np.arange(n))
    plan=fit['layouts']
    assert lp.score(md,old,cal)[0]==plan
    # Dimensions page x physical source x common sign probe x precision pair
    x=np.stack([np.array(c['probe'])/np.sqrt(2*c['T'])for c in cal])
    pool=lambda v:np.stack([v[:,owners==idx].sum(1)for idx in range(n)],1)
    xg=pool(x)
    fisher=xg**2
    sep=pool(x**2)
    writer=x[:,:n]**2
    geo=pool(np.stack([c['total'] for c in cal]))
    cond=pool(np.stack([c['cond'] for c in cal]))
    joint=np.mean([r["source"] for r in old['cal']],axis=0)
    np.testing.assert_allclose(joint,old['policy']['measures']['joint'],rtol=1.e-11)
    def relative(v):
        z=v.mean(0)
        return joint[:,None]*z[:,1:]/np.maximum(1.e-12,z[:,:1])
    rate=np.array([4.**(-b)+4.**(-c)for b,c in opts])
    risk=dict(fisher=fisher.mean((0,2)),separate=sep.mean((0,2)),writer=writer.mean((0,2)),
         content=relative(cond),response=relative(geo),geometry=geo.mean(0)[:,1:],
         joint_rate=joint[:,None]*rate)
    budget_gap={}
    for key,r in risk.items():
        np.testing.assert_allclose(r,fit['risks'][key],atol=1.e-14,rtol=1.e-12)
        exact,best=exact_dp(r,width)
        np.testing.assert_allclose(loss(r,plan[key]),exact,rtol=1.e-12,atol=1.e-15)
        budget_gap[key]=exact-best
    assert np.allclose(risk['fisher'][:-2],risk['separate'][:-2],rtol=1.e-12,atol=1.e-15)
    def summary(z):
        p=z/z.sum()
        return dict(frac=p.tolist(),ess=float(1/(p@p)),maximum=float(max(p)),peak=int(p.argmax()))
    E=dict(sha=sha(ROOT/'results'/f'Low{tag}.json'),lengths=[x['length']for x in cal],
           T=[x['T']for x in cal],calibration=fit["training_s"],steps=len(cal),
           base_diff_max=float(max(max(x['base_diff']) for x in cal)),zero_sum=max(x["zero_sum"] for x in cal),
           width=width.tolist(),gap=budget_gap,layouts=plan,methods={},stability={},cross={},observations={})
    def projections(z):return np.stack([xg[:,i,:,opts.index(tuple(o))]for i,o in enumerate(z)],1)
    E['all_candidate_energy']=summary(fisher.sum((1,2,3)))
    E['selected_cost']={k:summary((projections(z)**2).sum((1,2)))for k,z in plan.items()}
    E['probe_comparisons']={}
    for key in ('separate','joint_rate','u22'):
        # Fixed layouts, not independent evidence after these same probes were used to choose them.
        left=projections(plan['fisher'])
        right=projections(plan[key])
        for form in ['additive','coherent']:
            def cost(y):
                return (y**2).sum(1) if form=='additive' else y.sum(1)**2
            a=cost(left)-cost(right)
            E['probe_comparisons'][key+'_'+form]=dict(fisher_minus=float(a.mean()),probe_diffs=a.mean(0).tolist(),
                page_diffs=a.mean(1).tolist(),positive_signs=int((a.mean(0)>0).sum()),
                positive_pages=int((a.mean(1)>0).sum()))
    E['candidate_relative']=dict()
    for k,z in plan.items():
        r=projections(z)
        E['methods'][k]=dict(
            additive=loss(risk['fisher'],z),
            coherent=float((r.sum(1)**2).mean()), # diagnostic, not the additive objective
            diagonal=loss(risk['separate'],z),
            credit=loss(risk['joint_rate'],z),
            one_frac=np.average(np.array(z)==1,axis=0,weights=width).tolist(),
            distance_to_fisher=dist(z,plan["fisher"],width))
        arr=np.array(fit['risks']['fisher'])
        E['candidate_relative'][k]={str(i):[float(score[i,opts.index(tuple(z[i]))]) for score in (risk['fisher'],risk['separate'])] for i in (n-2,n-1)}
    def solve(a):return lp.solve(price,a.mean((0,2)))
    rng=np.random.default_rng(62808)
    rp=rng.multinomial(8,np.full(8,1/8),size=(256,12))
    for label,y in [('fisher',fisher),('separate',sep),('writer',writer)]:
        whole=plan[label]
        drop_sign=[solve(np.delete(y,j,axis=2))for j in range(8)]
        drop_page=[solve(np.delete(y,j,axis=0))for j in range(12)]
        halves=[];held=[];opposite=[]
        for chosen in combinations(range(8),4):
            rest=sorted(set(range(8))-set(chosen))
            z=solve(y[:,:,chosen])
            halves.append(z)
            opp=solve(y[:,:,rest])
            opposite.append(dist(z,opp,width))
            other=y[:,:,rest].mean((0,2))
            held.append([loss(other,z),loss(other,opp),loss(other,plan['joint_rate'])])
        # Probe-index splitting shares images. Resample independently within each page to avoid
        # pretending a single seed index represents one coherent calibration page.
        empirical=np.einsum('ijh,jnhk->ink',rp,y,optimize=True)/(12*8)
        repl=[lp.solve(price,v)for v in empirical]
        counts=stability(drop_sign,whole,width)
        test=np.array(held)
        E['stability'][label]=dict(sign=counts,page=stability(drop_page,whole,width),
                half=stability(halves,whole,width),bootstrap=stability(repl,whole,width),
                sign_plans=drop_sign,page_plans=drop_page,
                delete_moved=[dist(z,whole,width)for z in drop_page],
                opposite_equal=sum(int(not d[0])for d in opposite)//2,
                half_oos_relative=float(test[:,0].mean()/test[:,1].mean()-1),
                half_oos_vs_rate=sum(int(x[0]<x[2])for x in test))
    # Counterfactual constraints and model reductions, all on the existing calibration signal.
    others={}
    def additive(table):
        t=table.reshape(n,5,5)
        a=t.mean(1,keepdims=True)+t.mean(2,keepdims=True)-t.mean((1,2),keepdims=True)
        return (a-a.min((1,2),keepdims=True)).reshape(n,25)
    base=risk['fisher']
    weighted=lambda v:v/np.maximum(1.e-24,v.sum((1,2,3),keepdims=True))
    for name,cost in [('pair_additive',additive(base)),('unit_page',weighted(fisher).mean((0,2)))]:
        others[name]=lp.solve(price,cost)
    for axis,beta in [('low',2.),('high',8.)]:
        others['joint_base_'+axis]=lp.solve(price,joint[:,None]*np.array([beta**-i+beta**-j for i,j in opts]))
    others['mirrored_rate']=[pair[::-1] for pair in plan['joint_rate']]
    np.testing.assert_allclose(loss(risk['joint_rate'],others['mirrored_rate']),loss(risk['joint_rate'],plan['joint_rate']))
    np.testing.assert_equal(loss(risk['joint_rate'],plan['u13']),loss(risk['joint_rate'],plan['u31']))
    # If 1-bit is forbidden on both sides only u22 remains in this exact budget.
    for key in ['fisher','joint_rate']:
        for label in ['K','V','both']:
            t=risk[key].copy()
            bad=[j for j,(k,v)in enumerate(opts) if (label!='V'and k==1) or (label!='K'and v==1)]
            t[:,bad]=1000*(t.max()+1)
            alt=lp.solve(price,t)
            if label=='both':assert alt==plan['u22']
            others[key+'_no1'+label]=alt
    E['extra']={k:dict(layout=z,delta=dist(z,plan['fisher'],width),fisher=loss(risk['fisher'],z),joint_rate=loss(risk['joint_rate'],z)) for k,z in others.items()}
    # Physical receipts and logical owner counts.
    maxslack=0
    for idx,item in enumerate(d['items']):
        assert item['index']==idx and item['duplicate'] and item['answers']['fisher']==item['answers']['repeat']
        assert sorted(item['order'])==list(range(item['N']))
        N=item['N']; S=item['s']; H=md['heads']
        charge=N*sum(price)//8+sum(price)+4*N*H*n
        common=4*(8+md['n']+5*n)+S*sum(price)
        for key,row in item['storage'].items():
            used=charge if key in plan else (N*sum(price) if key=='full' else np.dot(item['rows'][key],price))
            assert row['charge']==used and row['bytes']==used+common
            if key in ('cal','global_weight'):
                assert 0<=charge-used<min(price)
                maxslack=max(maxslack,int(charge-used))
    E['max_slack_vs_row']=maxslack
    E['file_bounds']={k:[min(u['storage']['fisher'][k]for u in d['items']),max(u['storage']['fisher'][k]for u in d['items'])]for k in ['bytes','charge']}
    E['duplicate_layouts']=[(x,y) for x,y in combinations(plan,2) if plan[x]==plan[y]]
    for x0,y0 in combinations(plan,2):
        E['cross'][x0+' vs '+y0]=dict(move=dist(plan[x0],plan[y0],width),
            same_first=sum(u['answers'][x0]['first']==u['answers'][y0]['first'] for u in d['items']),
            same_pair=sum(u['answers'][x0]==u['answers'][y0] for u in d['items']))
    score_file=ROOT/'results'/f'Low{tag}_scores.csv'
    if score_file.exists():
        rows=list(csv.DictReader(score_file.open(encoding='utf8')))
        for key in sorted(set(r['name']for r in rows)):
            samples=sorted((r for r in rows if r['name']==key),key=lambda r:int(r['index']))
            assert len(samples)==96
            assert all((x["image"]==y["src"] and int(x["total"])==y["storage"][key]["bytes"])for x,y in zip(samples,d["items"]))
            U=np.array([float(r['u'])for r in samples])
            assert np.allclose(U,[min(float(r['first']),float(r['own']))for r in samples])
            KL=np.array([r['firstkl'][key]for r in d['items']])
            np.testing.assert_allclose(KL,[float(z['firstkl'])for z in samples],rtol=1e-6,atol=1e-9)
            E['observations'][key]=dict(U=float(U.mean()),firstkl_mean=float(KL.mean()),
                firstkl_median=float(np.median(KL)),firstkl_p90=float(np.quantile(KL,.9)),
                firstkl_max=float(KL.max()),KL_fraction_worst5=float(np.sort(KL)[-5:].sum()/KL.sum()) if KL.sum()>0 else 0)
    trace={}
    for rec in d['items']:
        j=rec['index']
        if rec['native'] is not None:trace[j]={**rec['solo'],'native':rec['native']}
    E['audits']=dict(n_solo=len(trace),diffs=[])
    for j,masks in trace.items():
        for name,pair in masks.items():
            for u,kind in enumerate(['first','own']):
                name2=name if name!='native'else'full'
                if pair[u]!=d['items'][j]['answers'][name2][kind]:
                    E['audits']['diffs'].append([j,name,kind])
    return E
if __name__=='__main__':
    for tag in sys.argv[1:] or ['B']:
        assert tag in ('B','E','N','M')
        a=audit(tag)
        p=HERE/f'low_{tag}_review.json'
        p.write_text(json.dumps(a,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')
        print(tag,a['sha'],a['gap'],a['audits'])
        print('candidates top',a['all_candidate_energy']['maximum'],a['all_candidate_energy']['peak'])
        for k in ['fisher','separate','joint_rate','u22']:
            r=a['methods'][k]; print(k,'proxy/complete/diag',*[round(r[y],6)for y in ('additive','coherent','diagonal')],'obs',a['observations'].get(k,{}).get('U'),a['observations'].get(k,{}).get('firstkl_mean'),'move',r['distance_to_fisher'])
        for k in ['fisher','separate']:
            x=a['stability'][k]
            print(k,'same/dropped1,4,bootstrap,page',*[x[s]['same']for s in ('sign','half','bootstrap','page')],'paired',x['opposite_equal'],'half OOS delta',x['half_oos_relative'],'highest delete',max(x['delete_moved']))

