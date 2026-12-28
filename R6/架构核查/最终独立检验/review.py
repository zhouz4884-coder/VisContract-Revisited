"""Local reproducibility check. Run python -B review.py. No model, network, or result-dependent choices."""
import hashlib, json, math, sys, zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
BASE=OUT.parents[1]
R=BASE/'results'
sys.path[:0]=[str(BASE/v) for v in ('Doc_test','Chart_test')]
import score_r6doc as doc
import score_r6chart as chart
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(p):return json.loads(p.read_bytes())
def key(stage,t):return stage+('Fix' if t=='B' else '')+t
def binary(stage,t):return R/(key(stage,t)+'.json')
def read(stage,t):
    p=binary(stage,t)
    d=data(p)
    check=data(R/(p.stem+'_summary.json'))
    assert check['input_sha' if stage=='Main' else 'hash']==sha(p)
    return d,check
def csv(stage,t):
    return pd.read_csv(R/(key(stage,t)+'_scores.csv')).set_index('qid')
@lru_cache(None)
def grade(q,a):
    return 100*(doc if q.startswith('r6doc:') else chart).score_id(q,a)
def ascore(z):
    return {k:grade(z['qid'],u['text']) for k,u in z['answers'].items()}
def ks(z,src='loss',first=False):
    return np.array([z[src]['r'+str(i)][0] if first else np.mean(z[src]['r'+str(i)]) for i in range(sum(k[1:].isdigit() and k.startswith('r') for k in z[src]))])
def bt(x,js,ratio=1):
    h=np.array(js)
    b=x[h]/ratio-.5*(x[h-2]+x[h+2])
    seven=x[h[:,None]+np.arange(-3,4)]
    return b, seven@np.array([1,-2,-1,4,-1,-2,1])/4
def eq(a,b):return np.allclose(a,b,rtol=1.e-9,atol=1.e-9)
lock=data(BASE/'predictions.json')
assert lock['source']==sha(BASE/'prior.py') and lock['protocol']==sha(BASE/'protocol.md')
images={}
for task,path in [('doc','Doc_test'),('chart','Chart_test')]:
    f=BASE/path/(task+'_test96.zip')
    assert sha(f)==lock['input'][f.name]
    with zipfile.ZipFile(f) as z:
        for r in json.loads(z.read('index.json')):
            h=hashlib.sha256(z.read(r['id']+'.jpg')).hexdigest()
            assert h==r['sha']
            images[r['qs'][0]['id']]=h
assert len(images)==len(set(images.values()))==192
labels=set(doc.labels())|set(chart.labels())
assert labels==set(images)
engines={sha(p):p.name for p in BASE.glob('engine*.py')}
rows=[];audit=[];centers=[];effect=[];sensitivity=[]
def derive(t,env):
    r=lock['methods'][t]
    assert r==env['prior'] and env['predictions']==sha(BASE/'predictions.json')
    n=r['n']; split=n-r['shared'];layers=env['layers']
    assert len(layers)==n
    if t=='H':assert set(layers)=={'full_attention'}
    G=set([5,11,17,23,29]) if t=='H' else {i for i,v in enumerate(layers) if v=='full_attention'}
    idx=list(range(n))
    owners=[j if j<split else max(k for k in range(split) if (k in G)==(j in G)) for j in idx]
    role=['reuse' if owners[i]!=i else ('private' if owners.count(i)==1 else 'source') for i in idx]
    core=sorted(j for j in G if 3<=j<n-3 and not (set(range(j-3,j+4))-{j})&G)
    P=[j for j in core if set(role[j-3:j+4])=={'private'}]
    U=[j for j in core if set(role[j-3:j+4])=={'reuse'}]
    assert owners==r['owner'] and P==r['private'] and U==r['reuse'] and core==r['groups']['center']
    ratio=r['global_dim']//r['local_dim']
    g=sorted(j for j in G if j<split)
    local=sorted(j-h for j in g for h in range(1,ratio+1))
    price=np.array([4*r['heads']*(r['global_dim'] if i in g else r['local_dim']) for i in range(split)])
    assert np.array_equal(price,r['price']) and g==r['sources']['global'] and local==r['sources']['equal_cost']
    assert price[g].sum()==price[local].sum()
    arms=env['arms']
    def check(drop,keep,js):
        assert sorted(arms[drop])==sorted(js) and sorted(arms[keep])==sorted(set(idx)-set(js))
    for name,shift in [('center',0),('left',-1),('right',1),('pre2',-2),('post2',2)]:
        check('drop_'+name,'keep_'+name,[j+shift for j in core])
    for name,src in [('global',g),('equal_cost',local)]:
        check('sourceDrop_'+name,'sourceKeep_'+name,[j for j in idx if owners[j] in src])
    if U:
        for name,src in [('sharedG',g[-1:]),('sharedL',local[-ratio:])]:
            check('tail_'+name,'alone_'+name,[j for j in idx if owners[j] in src])
    return r,price,g,local,P,U,ratio

def verify(t):
    a,main_summary=read('Main',t)
    b,price_summary=read('Price',t)
    test,_=read('Audit',t)
    main=csv('Main',t);price=csv('Price',t)
    r,cost,g,l,P,U,w=derive(t,a['env'])
    ss=b['env']['policy']['sets']
    assert ss['structural']==g and ss['local']==l
    xchg=sorted(g[:-1]+l[-w:]) if U else l
    assert cost[xchg].sum()==cost[g].sum()
    assert not set(images.values())&{z['src'] for z in b['env']['cal']}
    assert len(b['env']['cal'])==12
    assert all(e['env']['engine']==a['env']['engine'] for e in [b,test])
    assert a['env']['script']==sha(BASE/'run.py') and b['env']['algorithm']==sha(BASE/'value_plan.py')
    assert b['env']['prior']==test['env']['prior']==r
    assert len(a['items'])==len(b['items'])==len(main)==len(price)==192
    assert set(main.index)==set(price.index)==set(images)
    for h in test['items']:
        q=h['input'];u=h['tests']
        assert h['suffix_error']==0 and h['src']==images[h['qid']]
        assert u['global']['bytes']==u['equal']['bytes']==(q['end']-q['n']+q['m'])*cost.sum()+(q['n']-q['m'])*cost[g].sum()
    assert len(test['items'])==8
    direct=sum(h['tests'][z]['direct']['same'] for h in test['items'] for z in ('high','drop','global','equal'))
    compact=sum(h['tests'][z]['compact']['same'] for h in test['items'] for z in ('high','global','equal'))
    groups={z['qid']:z for z in b['items']}
    for v in a['items']:
        q=v['qid'];p=groups[q];x=v['input'];y=v['answers']
        assert images[q]==v['src']==p['src']==main.loc[q,'image']==price.loc[q,'image']
        assert x==p['inputs'] and v['set']==p['set']
        assert v['control']['duplicate'] and p['dup'] and p['answers']['reference']==p['answers']['structural']
        assert x['seed']==0 and x['m']==(x['n']+15)//16 and x['shared_controls']==2*r['shared']
        assert not r['window'] or x['length']+24<r['window']
        N=x['n'];m=x['m'];role=v['set'];fixed=(x['end']-N)*cost.sum()
        cap=m*cost.sum()+(N-m)*cost[g].sum()
        for method,amt in p['bill'].items():
            if method=='full':expected=N*cost.sum()
            elif method in ('even','even_ind'):expected=cap//cost.sum()*cost.sum()
            else:
                choose=xchg if method=='exchange' else (g if method=='reference' else ss[method])
                expected=m*cost.sum()+(N-m)*cost[choose].sum()
                assert expected==cap
            assert amt==expected
        T=min(4,len(y['full']['ids'])+int(y['full']['eos']))
        assert all(len(u)==T for u in v['loss'].values())
        assert np.max(np.abs(v['loss']['full']))<2.e-5
        c=ascore(v);d=ascore(p)
        # The original CSV reused *_last for a signed gap rather than the raw arm.
        expected=c.copy()
        for op,sign in [('drop',-1),('keep',1)]:
            if op+'_vs_last' not in main and not eq(main.at[q,op+'_last'],c[op+'_last']):
                expected[op+'_last']=sign*(c[op+'_center']-c[op+'_last'])
        assert eq(list(expected.values()),[main.at[q,k] for k in expected])
        assert eq(list(d.values()),[price.at[q,k] for k in d])
        score=ks(v);B,V=bt(score,P)
        repeated=bool(v['control']['teacher_stable'])
        xr=dict(tag=t,task=role,image=v['src'],index=v['index'],N=N,m=m,cap=cap,dense=N*cost.sum(),fixed=fixed,
                end=x['end'],length=x['length'],suffix=x['length']-x['end'],visibility=x['visibility'],
                native_equal=int(v['control']['top_same']),teacher_ok=int(repeated),
                no_eos_mismatch=int(not repeated and len(y['full']['ids'])>=4),teacher_n=T,
                B=B.mean(),T=V.mean(),B_unit=bt(score,P,w)[0].mean(),B_first=bt(ks(v,first=True),P)[0].mean(),
                drop=.5*(c['drop_left']+c['drop_right'])-c['drop_center'],
                keep=c['keep_center']-.5*(c['keep_left']+c['keep_right']),
                raw_drop_last=c['drop_last'],raw_keep_last=c['keep_last'],
                drop_vs_last=c['drop_last']-c['drop_center'],keep_vs_last=c['keep_center']-c['keep_last'],
                drop2=.5*(c['drop_pre2']+c['drop_post2'])-c['drop_center'],
                keep2=c['keep_center']-.5*(c['keep_pre2']+c['keep_post2']),
                cost_drop=c['sourceDrop_equal_cost']-c['sourceDrop_global'],
                cost_keep=c['sourceKeep_global']-c['sourceKeep_equal_cost'],
                structural=d['structural'],local=d['local'],joint=d['joint'],writer=d['writer'],exchange=d['exchange'],
                vs_exchange=d['structural']-d['exchange'],vs_joint=d['structural']-d['joint'],vs_writer=d['structural']-d['writer'],
                joint_writer=d['joint']-d['writer'],vs_even=d['structural']-d['even_ind'],vs_read=d['structural']-d['read'],
                vs_local=d['structural']-d['local'],vs_full=d['structural']-d['full'],full=c['full'],
                full_repeat_same=int(y['full']==p['answers']['full']),source_repeat_same=int(y['sourceKeep_global']==p['answers']['structural']))
        for j,u,both in zip(P,B,V):
            xr['b'+str(j)]=u
            xr['t'+str(j)]=both
        xr['first_id']=y['full']['ids'][0] if y['full']['ids'] else -1
        for j in range(T):
            yj=np.array([v['loss']['r'+str(i)][j] for i in range(r['n'])])
            xr['B_at'+str(j)]=bt(yj,P)[0].mean()
        if U:
            xr.update(reused=bt(score,U)[0].mean(),reusedT=bt(score,U)[1].mean(),
                      tail=c['tail_sharedL']-c['tail_sharedG'],alone=c['alone_sharedG']-c['alone_sharedL'],
                      global_writer=score[g[-1]],global_source=np.mean(v['loss']['s'+str(g[-1])]))
        if t in 'GH':
            xr.update(b_four=bt(score,[5,11,17,23])[0].mean(),t_four=bt(score,[5,11,17,23])[1].mean())
        if t in 'NM':xr['exclude9']=bt(score,[4,14])[0].mean()
        for variant,vals in v.get('extra',{}).items():
            xr['aux_'+variant]=bt(ks({'loss':vals}),P)[0].mean()
        for m0,origin in [('B','private_b'),('T','private_t'),('drop','drop_near'),('keep','keep_near'),('cost_keep','keep_source'),('cost_drop','drop_source')]:
            assert eq(xr[m0],main.at[q,origin])
        rows.append(xr)
    audit.append(dict(tag=t,engine=engines[a['env']['engine']],p1=str(P),tail=str(U),p2=str(r['groups']['center']),
                      full_sources=str(g),control_sources=str(l),exchanged=str(xchg),direct32=direct,compact24=compact,
                      identical_structural=str([k for k,v in ss.items() if v==g]),
                      joint_equals_read=ss['joint']==ss['read'],price_writer=str(ss['writer']),price_joint=str(ss['joint'])))

@lru_cache(None)
def draws(n):
    m=np.random.default_rng(6122811).integers(n,size=(50000,n),dtype=np.int64)
    cnt=np.zeros((len(m),n),float)
    np.add.at(cnt,(np.arange(len(m))[:,None],m),1.)
    return cnt/n
def stat(t,task,frame,codes):
    keys=[k for k in codes if k in frame and frame[k].notna().all()]
    y=frame[keys].to_numpy(dtype=float)
    emp=draws(len(y))@y
    vals=[]
    for j,col in enumerate(keys):
        n=codes[col];z=y[:,j]
        lo,hi,lm,hm,ls,hs=np.quantile(emp[:,j],[.025,.975,.025/n,1-.025/n,.025/48,1-.025/48])
        u=dict(tag=t,task=task,metric=col,n=len(y),delta=z.mean(),lo=lo,hi=hi,adj=n,adj_lo=lm,adj_hi=hm,stress_lo=ls,stress_hi=hs,
               positive=int(np.sum(z>1e-8)),negative=int(np.sum(z< -1e-8)))
        if t!='G-H' and task=='chart' and col in ('vs_exchange','tail','alone','cost_drop','cost_keep','vs_joint','vs_even'):
            assert np.isin(z,[-100,0,100]).all()
            ndisc=u['positive']+u['negative']
            p=min(1.,2*sum(math.comb(ndisc,i) for i in range(min(u['positive'],u['negative'])+1))/2**ndisc)
            u.update(exact=p,exact_adj=min(1.,n*p))
        effect.append(u);vals.append(u)
    return {v['metric']:v for v in vals}
def process(f,t):
    for task,g in f.groupby('task',sort=False):
        assert len(g)==96 and g.image.is_unique
        p=lock['methods'][t]['private']
        B=g[['b'+str(i)for i in p]].to_numpy()
        for j in range(len(p)):
            without=np.delete(B,j,axis=1).mean(1)
            avg=B[:,j]
            s=draws(len(g))@np.column_stack([avg,without])
            centers.append(dict(tag=t,task=task,center=p[j],B=avg.mean(),lo=np.quantile(s[:,0],.025),hi=np.quantile(s[:,0],.975),
                           share=avg.mean()/B.mean()/len(p),loo=without.mean(),loo_lo=np.quantile(s[:,1],.025),loo_hi=np.quantile(s[:,1],.975)))
        codes=dict(B=6,T=6,B_unit=6,B_first=6,drop=12,keep=12,drop2=12,keep2=12,cost_drop=24,cost_keep=24,
             reused=6,reusedT=6,tail=24,alone=24,vs_exchange=8,vs_joint=12,vs_read=12,vs_even=12,vs_writer=12,
             joint_writer=12,vs_local=12,vs_full=12,exclude9=2,global_writer=1,global_source=1,b_four=2,t_four=2)
        stats=stat(t,task,g,codes)
        report=next(x for x in read('Main',t)[1]['summary'] if x['task']==task)
        for k,x in [('B','private_b'),('T','private_t'),('drop','drop_near'),('keep','keep_near'),('cost_drop','drop_source'),('cost_keep','keep_source')]:
            assert eq([stats[k]['delta'],stats[k]['adj_lo'],stats[k]['adj_hi']],[report[x],report[x+'_family_lo'],report[x+'_family_hi']])
        assert eq(report['private_loo_b'],min(np.delete(B,i,axis=1).mean() for i in range(len(p))))
        main=g.loc[(g.native_equal>0)&(g.no_eos_mismatch==0)]
        bad33=g.loc[~g.suffix.isin([30,31,32,33])]
        sens=dict(tag=t,task=task,nonvis=(g.end-g.N).mean(),cap_pct=100*g.cap.sum()/g.dense.sum(),
                  total_pct=100*(g.cap+g.fixed).sum()/(g.dense+g.fixed).sum(),visible_checks=int(g.visibility.sum()),
                  max_length=int(g.length.max()),max_length24=int(g.length.max()+24),short_margin=lock['methods'][t]['window']-int(g.length.max()+24),
                  top_mismatch=int(len(g)-g.native_equal.sum()),mismatch_4=int(g.no_eos_mismatch.sum()),
                  teacher_hit=int(g.teacher_ok.sum()),stable_B=g.loc[g.teacher_ok>0,'B'].mean(),
                  matching_n=len(main),matching_B=main.B.mean(),drop_match=main['drop'].mean(),keep_match=main.keep.mean(),
                  avoid33_n=len(bad33),avoid33_B=bad33.B.mean(),avoid33_drop=bad33['drop'].mean(),avoid33_keep=bad33.keep.mean(),
                  main_price_same_full=int(g.full_repeat_same.sum()),main_price_same_struct=int(g.source_repeat_same.sum()),
                  first24=g.iloc[:24].B.mean())
        if not lock['methods'][t]['window']:sens['short_margin']=np.nan
        sens['modal_first_count']=int(g.first_id.value_counts().max())
        for i in range(4):sens['B_at'+str(i)]=g['B_at'+str(i)].mean()
        if task=='doc':
            for c in ('aux_other','aux_none','aux_skip_first'):
                assert g[c].notna().sum()==24
                sens[c]=g[c].mean()
        sensitivity.append(sens)
if __name__=='__main__':
    for tag in 'AKNMBEGH':
        verify(tag)
        print('verified',tag,flush=True)
    df=pd.DataFrame(rows)
    for tag,g in df.groupby('tag',sort=False):process(g,tag)
    for task,q in df.groupby('task'):
        f=q.pivot(index='image',columns='tag',values=['b_four','t_four','cost_drop','cost_keep'])
        gh=pd.DataFrame({c:f[c]['G']-f[c]['H'] for c in ['b_four','t_four','cost_drop','cost_keep']})
        stat('G-H',task,gh,dict(b_four=4,t_four=4,cost_drop=4,cost_keep=4))
    wide=df.pivot(index='image',columns='tag',values='index')
    assert len(wide)==192 and wide.nunique(axis=1).eq(1).all()
    common=[]
    for task,g in df[df.tag.isin(list('AKNMBE'))].groupby('task'):
        for k in ['B','B_unit','drop','keep','vs_local','vs_joint']:
            z=g.pivot(index='image',columns='tag',values=k)
            for eps in (0.,1e-8,.001,.01):
                common.append(dict(task=task,metric=k,threshold=eps,all_six=int((z.min(axis=1)>eps).sum()),
                                   four_or_more=int(((z>eps).sum(axis=1)>=4).sum())))
    pd.DataFrame(common).to_csv(OUT/'common.csv',index=False)
    for name,z in [('audit',audit),('sensitivity',sensitivity),('effects',effect),('centers',centers),('paired',df)]:
        pd.DataFrame(z).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')

