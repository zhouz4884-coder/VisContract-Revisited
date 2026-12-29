"""CPU reconstruction of paired R9 A and B controls. No raw answers in outputs.
Run python -B analysis_A/analyze.py from R9. Outputs are re-created only under analysis_A/.
No dependencies on a9score or remote code. A missing/incomplete job is never analyzed.
"""
from pathlib import Path
from functools import lru_cache
from itertools import combinations
import sys, json, hashlib, csv, math
import numpy as np
if not __debug__:
    raise RuntimeError("assertions required")
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
P=HERE.parent
OLD=P.parent/'R8'
R=P/'results'
sys.path[:0]=[str(P),str(OLD/'Doc_dialog')]
import core9 as c
from score_dialog import score_id
sha=c.digest
load=c.read
sig=c.identity
D=load(OLD/'Doc_dialog/dialog96.json')
S=load(P/'split.json')
assert len(set(S['dev']))==len(set(S['parents'][str(i)]['parent']for i in S['dev']))==24
LOCK='8f61c01cda0bb2c463218b493395a67b7ca08754dcbedc45fb10c67030fe8361'
corners=['00','10','01','11']
outputs=dict()
checks={}
jobs={}
skip=[]
anomalies=[]
tables=[]
arms=[]
controls=[]
trace_rows=[]
trace_states=[]
source_files={}
def csvwrite(name,rows):
    if rows:
        with (HERE/name).open('w',newline='',encoding='utf-8')as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
@lru_cache(None)
def boots(n):
    return np.random.default_rng(6122811).integers(n,size=(50000,n))
def stats(a,ids,k=1,ci=True):
    x=np.asarray(a,float)
    n=len(x)
    assert x.shape==(len(ids),)and np.isfinite(x).all()
    hi=int(abs(x).argmax())
    out=dict(mean=float(x.mean()),median=float(np.median(x)),n=n,positive=int((x>1.e-7).sum()),
        negative=int((x< -1.e-7).sum()),largest_page=ids[hi],largest=float(x[hi]))
    if n>2:
        loo=(x.sum()-x)/(n-1)
        lto=(x.sum()-x[:,None]-x[None,:])[np.triu_indices(n,1)]/(n-2)
        out.update(drop_largest=float(loo[hi]),loo=[float(loo.min()),float(loo.max())],
            lto=[float(lto.min()),float(lto.max())])
    if ci and n>=12 and np.ptp(x)>0:
        a,b,d,e=np.quantile(x[boots(n)].mean(1),[.025,.975,.025/k,1-.025/k])
        out.update(ci=[a,b],k=k,adj=[d,e])
    return out
def arr(rows,k):
    return np.asarray([r[k]for r in rows],float)
def score(q,x):
    return 100*float(score_id(q,x['text']))
def src(name):
    env=load(R/name/'env.json')
    paths=sorted((R/name).glob("i????.json"))
    n=36 if name in ('Forecast','Truth')else len(S[env['split_name']])
    if len(paths)<n:
        skip.append([name,len(paths),n])
        return None
    assert [p.name for p in paths]==[f'i{i:04d}.json'for i in range(n)]
    for k,filename in [('script','a9path.py' if 'extension' in env else Path(env['args'][0]).name),('core','core9.py'),('base','cal0.json'),
      ('split','split.json'),('math','a9math.py'),('inc','a9inc.py'),('legacy','a9path.py'),
      ('locks','a9locks.py'),('base_runner','a9path.py'),('extension','a9extra.py')]:
        if k in env:
            assert sha(P/filename)==env[k],(name,k,filename)
    for k,fn in (('engine','engine4.py'),('dialog','dialog_io.py')):
        if k in env:assert sha(OLD/fn)==env[k]
    if env.get('forecast'):assert env['forecast']==LOCK
    files=[R/name/'env.json',*paths]
    source_files[name]={p.name:sha(p)for p in files}
    items=[load(p)for p in paths]
    if name not in ('Forecast','Truth'):
        assert [x['index']for x in items]==S[env['split_name']]
        for x in items:
            d=D[x['index']]
            assert x['src']==d['sha'] and x['qids']==[q['id']for q in d['qs']]
    jobs[name]=(env,items)
    return env,items
def decompose(z):
    a,b,d,e=z.get('kl',z.get('loss'))
    p=z.get('plus',z.get('add'))
    r=dict(k00=a,k10=b,k01=d,k11=e,plus=p,g0=b-a,g1=e-d,
           gamma=e-d-b+a,G=p-b-d+a,R=e-p)
    for k,v in r.items():
        key='G_KL' if k=='G' and 'G_KL'in z else k
        if key in z: assert math.isclose(v,z[key],abs_tol=1e-8)
    assert abs(r['gamma']-r['G']-r['R'])<1.e-8
    return r
def table_summary(rows):
    by={}
    for index in dict.fromkeys(x['index']for x in rows):
        z=[x for x in rows if x['index']==index]
        by[index]={k:float(np.mean([u[k]for u in z]))for k in z[0]if k not in ('job','version','index','arm','turn','part')}
    return by
def independent_truth():
    fe,fs=src('Forecast')
    te,ts=src('Truth')
    ge,gs=src('GridRead')
    lock=load(R/'Forecast/forecast.lock.json')
    assert sha(R/'Forecast/forecast.lock.json')==LOCK
    assert all(sha(R/'Forecast'/k)==v for k,v in lock['hashes'].items())
    assert lock['utc']<te['unlock_time']
    assert te['tables']==fe['tables']
    assert [r['index']for r in ts if r['part']=='dev']==S['dev']
    assert [r['index']for r in ts if r['part']=='cal']==list(range(12))
    assert all(te['tables'][a]==c.TABLES[a]for a in c.TABLES)
    assert ge['from_hash']==sha(R/'Truth/env.json')
    replay={r['index']:r for r in gs}
    obs=dict(lock_files=len(lock['hashes']),elapsed=te['unlock_time']-lock['utc'],predicted_matches=0,
            solo_pairs=0,first_seq_diff=0,own_seq_diff=0,U_diff=0)
    for f,t in zip(fs,ts):
        part=t['part'];i=t['index']
        assert (f['src'],f['idx'],f['part'])==(t['src'],i,part)
        assert len(f['turns'])==len(t['turns'])==(1 if part=='cal' else 2)
        if part=='dev':
            g=replay[i]
            assert g['src']==t['src'] and f['ids']==g['qids']
            for h,a in g['answers'].items():
                assert g['storage'][h]['sha']==t['files'][h]['sha']
                assert g['storage'][h]['bytes']==t['files'][h]['bytes']
                assert a['hashes'][0]==f['turns'][0]['history']
                if h in g['checks']:
                    b=g['checks'][h]
                    obs['solo_pairs']+=1
                    def util(q):return min(score(id_,q[k]) for id_,k in zip(g['qids'],('first','own')))
                    obs['first_seq_diff']+=a['first']!=b['first']
                    obs['own_seq_diff']+=a['own']!=b['own']
                    obs['U_diff']+=util(a)!=util(b)
        for j,(pred,true) in enumerate(zip(f['turns'],t['turns'])):
            assert pred['history']==true['history']
            assert all(true['logits'][h]==v for h,v in pred['predicted'].items())
            obs['predicted_matches']+=len(pred['predicted'])
            for a,v in true['rows'].items():
                z=decompose(v);w=pred['rows'][a];ids=[sig(y)for y in te['tables'][a]]
                assert all(k in pred['predicted'] for k in ids[:3]) and ids[3]not in pred['predicted']
                assert all(abs(z[k]-w[q])<1e-8 for k,q in [('k00','Dc'),('k10','Du'),('k01','Dv'),('plus','Dplus')])
                z.update(Rhat=w['R_later'],Rall=w['R_all'],gain_turn=abs(z['R'])-abs(z['R']-w['R_later']))
                if part=='dev':
                    costs=[]
                    for u,h in enumerate(ids):
                        ans=g['answers'][h]
                        assert sig(ge['plans'][a+corners[u]])==h
                        assert c.bill(te['prior'],te['tables'][a][u],g['N'],g['s'])==g['storage'][h]['bytes']
                        costs.append(100-min(score(q,ans[k])for q,k in zip(g['qids'],('first','own'))))
                    z.update(Uloss_g0=costs[1]-costs[0],Uloss_g1=costs[3]-costs[2],
                        Uloss_gamma=costs[3]-costs[2]-costs[1]+costs[0])
                tables.append(dict(job='Truth',part=part,index=i,version=a,arm='solo',turn=j,**z))
    checks['Forecast_and_truth']=obs
    return {t['index']:t for t in ts if t['part']=='dev'}
@lru_cache(None)
def archive(key):
    bank=load(OLD/'results'/f'Bank{key}.json')
    talk=load(OLD/'results'/f'Talk{key}.json')
    ref=load(P.parent/'R6'/'results'/('Price'+('Fix' if key=='B'else '')+key+'.json'))
    for tag,o in [('bank',bank),('talk',talk)]:
        assert o['attestation']['env']==S['receipts'][key][tag]
        def digest(r):return hashlib.sha256((json.dumps(r,ensure_ascii=False,indent=1)+'\n').encode()).hexdigest()
        assert digest(o['env'])==o['attestation']['env']
        assert all(digest(o['items'][i])==o['attestation']['items'][i]for i in S['dev']+S['smoke'])
    return bank,talk,ref

def read_case(name,env,records,truth):
    key=env['key'];part=env['part'];inc=bool(env.get('incremental'));prior=env['prior']
    bank,talk,ref=archive(key)
    assert env['origin']==ref['attestation']['env']and prior==ref['env']['prior']
    assert env['input_order']==S[env['split_name']]
    for k in ('config','code','version','torch','weight_files','prior'):
        assert env[k]==bank['env'][k],(name,k)
    seen=[];gaps=[];fwd=[];count=0;donors=0;changed={};changed_rows=[]
    for row in records:
        i=row['index'];b=bank['items'][i];a=talk['items'][i]
        assert b['src']==a['src']==row['src'] and row['qids']==a['qids']==b['qids']
        assert row['prefix_sha']=={k:z['sha']for k,z in b['storage'].items()}
        assert row['codebook']==sig(b['config']) and row['N']==b['N'] and row['s']==b['s']
        assert row['start']==row['s']+row['N']
        assert row['teacher']==sig([a['answers']['full'][k]['y']for k in ('first','own')])
        if key=='B' and i in truth:assert row['fixed_histories']==[j['history']for j in truth[i]['turns']]
        assert list(row['results'])==env['variants']
        for version,bundle in row['results'].items():
            design=bundle['design'];notes=design['notes']
            owners=prior['owner'];source=prior['sources']['global'][-1]
            assert design['source']==source and design['target']=={'N':24,'B':24,'E':29,'M':29}[key]
            assert design['readers']==[l for l,h in enumerate(owners)if h==source]
            tags=[p['name']for p in design['arms']]
            visible=[p['name']for p in design['arms'] if not p['follow']]
            assert len(set(tags))==len(tags)
            seen.append(len(tags))
            if part=='A0':
                for arm,col in [('cal','f'),('qu33','three'),('qcredit','six')]:
                    assert b['storage'][arm]['bytes']==notes['non_S_bytes'][arm]+notes['S_bytes'][col]+notes['common']
                    h=prior['heads'];price=prior['price']
                    assert notes['common']==4*(8+prior['n']+5*len(price))+row['s']*sum(price)
                    def charge(x,code):
                        n,u,v=code
                        if u==v==16:return n*price[x]
                        assert n==row['N']
                        return price[x]+4*h*n+price[x]*n*(u+v)//32
                    bills=[charge(x,v)for x,v in enumerate(b['config'][arm])]
                    assert bills[source]==notes['S_bytes'][col] and sum(bills)-bills[source]==notes['non_S_bytes'][arm]
                    if arm!='cal':
                        unit=min(p for x,p in enumerate(price)if x!=source)
                        target=notes['non_S_bytes'][arm]
                        assert notes['non_S_bytes'][arm+'_lo']==target//unit*unit
                        assert notes['non_S_bytes'][arm+'_hi']==-(-target//unit)*unit
                for base in ['qu33','qcredit']:
                    lo,mid,hi=[notes['non_S_bytes'][base+s]for s in ('_lo','','_hi')]
                    assert lo<=mid<=hi and hi-lo<=min(prior['price'])
            if 'groups' in design:
                assert notes['config']==c.TABLES[part]
                assert notes['costs']==[c.units(prior['price'],y)for y in notes['config']]
            meta=dict(job=name,part=part,version=version,index=i)
            by={t:dict(**meta,arm=t)for t in visible}
            for j,turn in enumerate(['first','fixed','own']):
                z=bundle[turn]
                if z is None:
                    assert j==2 and not env['autonomous']
                    continue
                tr=z['trace'];count+=1
                assert z['donor_check']and z['common']==(j<2)
                assert all(len(z[k])==len(tags)for k in ['tops','input_hash','fed_hash','lengths'])
                assert row['start']+z['width']+24<prior['window']
                assert 0<min(z['lengths'])<=max(z['lengths'])<=z['width']
                if inc and j<2:assert tr['noop_max']==0
                if j<2:
                    assert set(z['input_hash'])=={row['fixed_histories'][j]}
                    assert set(z['lengths'])=={a['answers']['full'][('first','own')[j]]['length']}
                    assert max(tr['query_checks'].values(),default=0)==0
                    assert np.isfinite(z['kl']).all()and len(z['kl'])==len(tags)and abs(z['kl'][0])<1.e-6
                    if inc:
                        gaps.append(z['fp32_kl_max_gap']);fwd.append(z.get('fp32_R_max_gap',0))
                    for t in visible:
                        ix=tags.index(t)
                        by[t]['kl_'+turn]=z['kl'][ix]
                        for q,val in zip(('dq2','dm2','mass'),tr['reader'][ix]):by[t][q+'_'+turn]=val
                        for q in ('delta_norm','cast_delta_norm'):
                            if q in tr:by[t][q+'_'+turn]=tr[q][ix]
                else:
                    assert not z['kl'] and z['width']==bundle['fixed']['width']
                for h,v in enumerate(design['arms']):
                    if v['follow']:
                        g=tags.index(v['follow'])
                        assert all(z[q][h]==z[q][g] for q in ('input_hash','fed_hash'))
                        donors+=1
                if z['generated']:
                    assert set(z['answers'])==set(visible)
                    for t,y in z['answers'].items():
                        assert len(y['ids'])<=24 and y['eos']==(len(y['ids'])<24)
                        by[t][turn]=score(row['qids'][min(1,j)],y)
                        by[t]['cut_'+turn]=int(not y['eos'])
                        old=version if part=='A1'and t=='raw' else 'full'if t=='full'else None
                        if part=='A0':old={'cal_f':'cal','qu33_three':'qu33','qcredit_six':'qcredit'}.get(t,old)
                        if old:
                            ref_ans=a['answers'][old].get(turn,a['answers'][old]['own'])['y']
                            col=version+'/'+t+'/'+turn
                            changed[col]=changed.get(col,0)+int(y!=ref_ans)
                            if y!=ref_ans:
                                changed_rows.append(dict(index=i,label=col,prev=score(row['qids'][min(j,1)],ref_ans),
                                    now=by[t][turn],fixed_prompt=(j<2 or z['input_hash'][tags.index(t)]==row['fixed_histories'][1])))
                else:
                    assert z['steps']==1 and not z['answers']
                for t,u in design['equal']:
                    if t in visible and u in visible:
                        if z['generated']:assert z['answers'][t]==z['answers'][u]
                        assert z['input_hash'][tags.index(t)]==z['input_hash'][tags.index(u)]
                        assert z['fed_hash'][tags.index(t)]==z['fed_hash'][tags.index(u)]
                        if j<2:
                            assert z['tops'][tags.index(t)]==z['tops'][tags.index(u)]
                            assert math.isclose(z['kl'][tags.index(t)],z['kl'][tags.index(u)],abs_tol=2.e-6)
                if j==2:continue
                ct=dict(**meta,turn=j,width=z['width'],slots=len(tags),steps=z['steps'])
                for k in ('direct_max','direct_bf16_max','m_reduction_gap','noop_max',
                          'same_source_H2','early_D2','current_D2','conditional_max'):
                    if k in tr:ct[k]=tr[k]
                for order,u in tr.get('identity',{}).items():
                    assert math.isclose(u['T'],u['D']+u['Q']+u['twice_inner'],rel_tol=1e-5,abs_tol=2e-5)
                    for k,v in u.items():ct[order+'_'+k]=v
                    for k in ('T','D','Q','twice_inner'):
                        assert math.isclose(np.mean(u['head_'+k]),u[k],rel_tol=2e-5,abs_tol=3e-5)
                    assert np.allclose(u['head_T'],np.array(u['head_D'])+u['head_Q']+u['head_twice_inner'],rtol=2e-5,atol=3e-5)
                for k in ('fp32_R_max_gap','fp32_kl_max_gap'):
                    if k in z:ct[k]=z[k]
                if 'groups'in design:
                    for g,slots in design['groups'].items():
                        tab=z['tables'][g]
                        assert max(abs(z['kl'][l]-v)for l,v in zip(slots,tab['loss']))<2.e-5
                        r=decompose(tab)
                        if i in truth:
                            d=truth[i]['turns'][j]['rows'][part]
                            for k in ('R','g0','g1','gamma','G'):
                                r['diff_solo_'+k]=r[k]-d[k]
                        human=dict(**meta,arm=g,turn=j,**r)
                        tables.append(human)
                        if g in tr.get('local',{}):
                            det=tr['local'][g]
                            for k,v in det.items():
                                if isinstance(v,(int,float)):ct[g+'_'+k]=v
                            if inc and (g=='early_with_9'or (g=='early'and part!='C')):
                                assert det['gap']<.002
                        if g in tr.get('removed',{}):
                            rem=tr['removed'][g]
                            if g!='alpha_norm':assert max(rem[k]for k in ('row','column','identity'))<.002
                            for k in ('outside_fraction','clipped'):
                                if k in rem:ct[g+'_'+k]=rem[k]
                            for k in ('injected_norm','after_cast_norm'):
                                ct[g+'_'+k]=float(np.mean(rem[k]))
                                ct[g+'_'+k+'_zero']=float(np.mean(np.asarray(rem[k])==0))
                        if g in tr.get('autonomous_H',{}):
                            rem=tr['autonomous_H'][g]
                            for k in ('requested','actual','after_cast'):ct[g+'_'+k]=float(np.mean(rem[k]))
                            if g!='alpha_norm':assert np.allclose(rem['actual'],rem['requested'],rtol=.002,atol=.0001)
                controls.append(ct)
            baseline=dict(A1='C',A2low='C',A3='cc').get(part)
            for t,arm in by.items():
                for field in ('kl','dq2','dm2','mass','delta_norm','cast_delta_norm'):
                    if field+'_first'in arm:arm[field]=(arm[field+'_first']+arm[field+'_fixed'])/2
                if 'own'in arm:
                    arm['U']=min(arm['first'],arm['own'])
                    arm['U_fixed']=min(arm['first'],arm['fixed'])
                    arm['both']=100*int(arm['U']==100)
                    if baseline:
                        for k in ('first','fixed','own'):
                            v=bundle[k]['answers']
                            arm['seq_diff_'+k]=int(v[t]!=v[baseline])
                            arm['top_diff_'+k]=int(bundle[k]['tops'][tags.index(t)]!=bundle[k]['tops'][tags.index(baseline)])
                if 'own'in arm and bundle['own']['input_hash'][tags.index(t)]==row['fixed_histories'][1]:
                    assert bundle['own']['answers'][t]==bundle['fixed']['answers'][t]
                if part=='A0'and t not in ('full','dup'):
                    source_type,suffix=t.removeprefix('lock_').rsplit('_',1)
                    arm['bytes']=notes['common']+notes['non_S_bytes'][source_type]+notes['S_bytes'][suffix]
                arms.append(arm)
    checks[name]=dict(n=len(records),slots=sorted(set(seen)),turn_checks=count,donor_pairs=donors,
                      incremental=inc,fp32_R_max_gap=max(fwd,default=None),
                      fp32_kl_max_gap=max(gaps,default=None),seq_diff_R8=changed,seq_diff_details=changed_rows)

def add_trace(name,env,items,truth):
    tag=env['part']
    inc=jobs['Inc'+tag][1]
    f={r['idx']:r for r in jobs['Forecast'][1]if r['part']=='dev'}
    iv={r['index']:r['results']['lock']for r in inc}
    for r in items:
        i=r['index']
        for j,u in enumerate(r['turns']):
            sol=truth[i]['turns'][j]
            bat=iv[i][('first','fixed')[j]]
            assert u['history']==sol['history']==bat['input_hash'][0]
            z=u['conditions'];solo=z['solo']
            assert all(z['batch'][k]==z['sham'][k]for k in z['batch'] if k!='intermediates')
            assert all(z['batch']['intermediates'][k]==v for k,v in z['sham']['intermediates'].items())
            assert [f[i]['turns'][j]['teacher']]+[sol['logits'][sig(v)]for v in c.TABLES[tag]]==solo['sha']
            assert [bat['full_sha']]+bat['raw_sha']==z['batch']['sha']
            for condition,v in z.items():
                t=decompose(v['table']);p=decompose(v['pinned_teacher'])
                d=t['R']-solo['table']['R']
                row=dict(job=name,index=i,turn=j,condition=condition,length=u['length'],width=v['width'],
                  **t,pinned_R=p['R'],delta_R=d,abs_delta_R=abs(d),delta_pinned=p['R']-solo['table']['R'],
                  logit_absmax=max(v['absmax']),paired_kl=float(np.mean(v['paired_kl'])),
                  sha_equal_slots=sum(x==y for x,y in zip(v['sha'],solo['sha'])))
                trace_rows.append(row)
                for layer,values in v['intermediates'].items():
                    for slot,rho in zip(env['slots'],values):
                        trace_states.append(dict(job=name,index=i,turn=j,condition=condition,layer=layer,
                        slot=slot,**dict(zip(env['metrics'],rho))))
    rows=[z for z in trace_rows if z['job']==name]
    summary={}
    for condition in dict.fromkeys(z['condition']for z in rows):
        group=[z for z in rows if z['condition']==condition]
        summary[condition]=dict(n=len(group),mean_abs_R_error=float(arr(group,'abs_delta_R').mean()),
          pinned_mean_abs_R_error=float(abs(arr(group,'delta_pinned')).mean()),
          logit_max=float(arr(group,'logit_absmax').max()),mean_kl=float(arr(group,'paired_kl').mean()))
    checks[name]=summary

def b_report():
    out={}
    for job,part,version in dict.fromkeys((r['job'],r['part'],r['version'])for r in tables):
        sel=[x for x in tables if (x['job'],x['part'],x['version'])==(job,part,version)]
        ids=list(dict.fromkeys(x['index']for x in sel))
        block={tag:table_summary([q for q in sel if q['arm']==tag])for tag in dict.fromkeys(z['arm']for z in sel)}
        ref='solo' if job=='Truth'else 'natural'
        metrics={}
        for g,vals in block.items():
            assert list(vals)==ids
            m={}
            for k in next(iter(vals.values())):
                x=np.array([vals[i][k]for i in ids])
                m[k]=stats(x,ids,7,ci=g in ('natural','solo')and k in ('R','g0','g1','G','gamma'))
                if g!=ref and k in ('R','G','gamma','g0','g1'):
                    y=np.array([block[ref][i][k]for i in ids])
                    m['natural_minus_'+k]=stats(y-x,ids,7,ci=k in ('R','gamma')and job.startswith('Inc'))
                    if k=='R':
                        m['absolute_effect']=stats(abs(y-x),ids,ci=False)
                        m['abs_residual_reduction']=stats(abs(y)-abs(x),ids,ci=False)
            if job=='Truth':
                r=np.array([vals[i]['R']for i in ids])
                h=np.array([vals[i]['Rhat']for i in ids])
                m['gain_page']=stats(abs(r)-abs(r-h),ids,7)
            else:
                p=[v for v in sel if v['arm']==g]
                m['turn_absmax_vs_solo']=max((abs(v['diff_solo_R'])for v in p if 'diff_solo_R'in v),default=None)
                m['turn_absmax_vs_natural']=max(abs(v['R']-u['R'])for v,u in zip(p,[z for z in sel if z['arm']==ref]))
                if jobs[job][0].get('incremental')and g in ('raw','zero'):
                    assert m['turn_absmax_vs_natural']==0
            metrics[g]=m
        out[job+'/'+part+'/'+version]=metrics
    return out

def a_report():
    report={};vmap={};gs={}
    for job,version in dict.fromkeys((r['job'],r['version'])for r in arms):
        env,items=jobs[job]
        part=env['part']
        block=[q for q in arms if q['job']==job and q['version']==version]
        ids=[u['index']for u in items]
        by={t:[q for q in block if q['arm']==t]for t in dict.fromkeys(u['arm']for u in block)}
        assert all([q['index']for q in r]==ids for r in by.values())
        get=lambda t,x='kl':arr(by[t],x)
        free='U'in block[0]
        means={t:{k:float(arr(z,k).mean())for k in z[0]if k not in ('arm','index','part','job','version')}for t,z in by.items()}
        stats_by={};entry=dict(means=means,contrasts=stats_by)
        report[job+'/'+version]=entry
        vmap[job,version]=by
        def contrast(title,base,arm,ci=False):
            z=dict(kl_gain=stats(get(base)-get(arm),ids,6,ci))
            if free:
                for k in ('U','U_fixed','first','own','fixed','both'):
                    z[k]=stats(get(arm,k)-get(base,k),ids,6,ci=k=='U'and ci)
            if 'bytes'in by[arm][0]:
                z['cost_diff']=stats(get(arm,'bytes')-get(base,'bytes'),ids,ci=False)
            stats_by[title]=z
        if part in ('A1','A2low'):
            for suffix in ('','_first','_fixed'):
                g=get('fixKV','kl'+suffix)-get('fixQ','kl'+suffix)
                entry['G'+suffix]=stats(g,ids,6)
                if not suffix:gs[job,version]=g
            for t in by:
                if t not in ('C','full','duplicate'):
                    contrast(t,'C',t,t in ('fixKV','fixQ','same','other','m_same','m_other','both'))
            for a,b in [('same','wrong'),('same','depth'),('other','same'),('m_other','m_same'),
                        ('fixQ','sham'),('fixKV','sham'),('both','fixQ'),('fixQ','post')]:
                contrast(a+'_vs_'+b,b,a,ci=job.startswith('Inc'))
            for p,b in [('','fixQ'),('m_','m_both')]:
                entry[p+'interaction_gain']=stats(get(p+'same')+get(p+'other')-get(b)-get('C'),ids,6)
        elif part=='A3':
            for t in by:
                if t not in ('full','cc'):contrast(t,'cc',t)
            entry['gamma']=stats(get('both')+get('cc')-get('early')-get('current'),ids,6)
        elif part=='A0':
            for a,b in combinations(('cal','qu33','qcredit'),2):
                for x,y in combinations(('f','six','three'),2):
                    for metric in (['kl','U']if free else ['kl']):
                        for prefix in ('','lock_'):
                            def slope(rate):
                                return get(prefix+b+'_'+rate,metric)-get(prefix+a+'_'+rate,metric)
                            delta=slope(y)-slope(x)
                            entry[prefix+'gamma_'+metric+'_'+a+'_'+b+'_'+x+'_'+y]=stats(delta,ids,6,ci=free)
            for col in ('f','six','three'):
                for b in ('qu33','qcredit'):
                    for t in ('cal',b+'_lo',b+'_hi'):
                        contrast(b+'_'+col+'_vs_'+t,t+'_'+col,b+'_'+col,ci=free)
                    contrast('lock_'+b+'_'+col,'lock_cal_'+col,'lock_'+b+'_'+col)
            for pair in [('cal_f','qu33_three'),('cal_f','qcredit_six'),('qu33_three','qcredit_six')]:
                contrast(pair[1]+'_vs_'+pair[0],*pair,ci=free)
            for b in ('cal','qu33','qcredit'):
                contrast(b+'_3_to_6',b+'_three',b+'_six',ci=free)
                contrast(b+'_6_to_f',b+'_six',b+'_f',ci=free)
        elif free:
            layout=items[0]['results'][version]['design']
            for g in layout['groups']:
                tags=[layout['arms'][q]['name']for q in layout['groups'][g]]
                a,b,d,e=[100-get(t,'U')for t in tags]
                entry[g+'_Uloss_gamma']=stats(e-d-b+a,ids,ci=False)
                for cell,t in zip(corners,tags):
                    contrast(t,'natural_'+cell,t)
    for job,v in gs:
        if v=='qcredit' and (job,'qu33')in gs:
            ids=[u['index']for u in jobs[job][1]]
            report[job+'/deltaG']=stats(gs[job,v]-gs[job,'qu33'],ids,6)
    return report,vmap
def cross_checks(vmap):
    out={}
    for a,u,b,v in [('A0free','A0','A0B','A0'),('A1B','qu33','Inc1','qu33'),('A1B','qcredit','Inc1','qcredit'),
        ('A3B','A3','Inc3','A3'),('EarlyLow','0','IncLow','0')]:
        if (a,u)not in vmap or (b,v)not in vmap:continue
        x,y=vmap[a,u],vmap[b,v]
        p={}
        for t in x:
            if t not in y:continue
            assert [q['index']for q in x[t]]==[q['index']for q in y[t]]
            d=arr(x[t],'kl')-arr(y[t],'kl')
            p[t]=dict(mean=float(np.mean(d)),max=float(np.max(abs(d))))
            if 'U'in x[t][0]and 'U'in y[t][0]:
                p[t]['U_changed']=int((arr(x[t],'U')!=arr(y[t],'U')).sum())
        out[a+'_'+u+'minus'+b+'_'+v]=p
    if all(k in jobs for k in ('IncC','IncN','IncD')):
        data={k:jobs['Inc'+k][1]for k in ('C','N','D')}
        for a,b,slots in [('N','C',[0,1]),('C','D',[2,3])]:
            diff=[]
            for x,y in zip(data[a],data[b]):
                for turn in ('first','fixed'):
                    u,v=[q['results']['lock'][turn]for q in (x,y)]
                    assert u['full_sha']==v['full_sha']and u['input_hash'][0]==v['input_hash'][0]
                    assert all(u['raw_sha'][i]==v['raw_sha'][i]for i in slots)
                    diff.extend(abs(u['tables']['natural']['loss'][i]-v['tables']['natural']['loss'][i])for i in slots)
            out['corners_'+a+b]=dict(n=len(diff),max_abs_kl_diff=max(diff))
        controls_ncd={t:[]for t in ('bound_norm','bound_projection','bound_heads','H_error','mean_signal')}
        for n,crow,d in zip(data['N'],data['C'],data['D']):
            assert n['index']==crow['index']==d['index']
            for turn in ('first','fixed'):
                N,C,D=[row['results']['lock'][turn]for row in (n,crow,d)]
                assert N['tables']['early']==C['tables']['early_with_9']
                assert D['tables']['early']==D['tables']['early_with_9']
                assert N['tables']['early']['loss'][:2]==C['tables']['early']['loss'][:2]
                assert D['tables']['early']['loss'][2:]==C['tables']['early']['loss'][2:]
                left,right=[t['trace']['local']['natural'] for t in (N,C)]
                assert left['H']==right['H'] and left['head_H']==right['head_H']
                h=left['H']
                assert h>0
                controls_ncd['bound_norm'].append(.5*abs(left['difference']-right['difference']))
                # Orthogonal projection and reverse triangle inequality on the remainder.
                controls_ncd['bound_projection'].append(.5*math.hypot(
                    h*(left['projection']-right['projection']),left['orthogonal']-right['orthogonal']))
                controls_ncd['bound_heads'].append(.5*float(np.linalg.norm(
                    np.array(left['head_delta'])-right['head_delta'])))
                controls_ncd['H_error'].append(.5*(left['gap']+right['gap']))
                controls_ncd['mean_signal'].append(.5*(left['difference']+right['difference']))
        fx=[z['rows']for t in jobs['Forecast'][1]for z in t['turns']]
        errors=[]
        for point in fx:
            n,cv=point['N'],point['C']
            assert all(n[k]==cv[k]for k in ('h_later','h_all','by_reader','alpha_H','q_shift','a','d'))
            for h,k in [('h_later','R_later'),('h_all','R_all')]:
                term=2*np.dot(np.array(cv['e'])-n['e'],np.asarray(n[h]))
                errors.append(float(abs(cv[k]-n[k]-term)))
        assert max(errors)<1e-10
        names=[z['index']for z in data['N']]
        out['N_C_bridge']={k:stats(np.array(v).reshape(-1,2).mean(1),names,ci=False)for k,v in controls_ncd.items()}
        out['N_C_bridge'].update(forecast_same_h=len(fx),rhat_correction_max_error=max(errors))

    return out
def local_rank(vmap):
    summary={}
    for job,(env,raw)in jobs.items():
        if env.get('part')!='A1'or not {'qu33','qcredit'}<=set(env['variants']):continue
        ids=[d['index']for d in raw]
        paired={}
        out={}
        for version in ('qu33','qcredit'):
            by=vmap[job,version]
            pts=[]
            for j,i in enumerate(ids):
                h=[u for u in controls if u['job']==job and u['index']==i and u['version']==version]
                assert [v['turn']for v in h]==[0,1]
                scalar=lambda k:float(arr(h,k).mean())
                def val(k,t):return by[k][j][t]
                # Fixed local FF target. FC only repairs Q, CF only repairs KV.
                # Compare two residuals from different decomposition orders.
                d=scalar('forward_D')
                q=scalar('reverse_Q')
                heads=np.array([u['reverse_head_Q']for u in h])-np.array([u['forward_head_D']for u in h])
                assert math.isclose(float(heads.mean()),q-d,rel_tol=1.e-5,abs_tol=3.e-5)
                K=val('fixKV','kl');Q=val('fixQ','kl')
                row=dict(job=job,version=version,index=i,local_after_Q=d,local_after_KV=q,
                         G_m=q-d,head_Gm_positive=int((heads.mean(axis=0)>0).sum()),heads=heads.shape[1],
                         G=K-Q,G_first=val('fixKV','kl_first')-val('fixQ','kl_first'),
                         G_fixed=val('fixKV','kl_fixed')-val('fixQ','kl_fixed'),
                         KL_Q_gain=val('C','kl')-Q,KL_KV_gain=val('C','kl')-K,
                         m_Q_gain=scalar('forward_T')-d,m_KV_gain=scalar('forward_T')-q)
                if env.get('incremental'):
                    row.update(rounding_sensitivity=2*scalar('fp32_kl_max_gap'),
                         cast_Q=val('fixQ','cast_delta_norm'),cast_KV=val('fixKV','cast_delta_norm'))
                if env['autonomous']:
                    row.update(G_U=val('fixQ','U')-val('fixKV','U'),U_full=val('full','U'),
                            U_C=val('C','U'),U_full_minus_C=val('full','U')-val('C','U'),
                            U_Q_gain=val('fixQ','U')-val('C','U'),U_KV_gain=val('fixKV','U')-val('C','U'))
                pts.append(row)
                ranks.append(row)
            paired[version]=pts
            out[version]={k:stats(arr(pts,k),ids,6,k in ('G','G_m','G_U')) for k in pts[0] if k not in ('job','index','version')}
            out[version]['sign_agreement']=int(((arr(pts,'G_m')<0)==(arr(pts,'G')<0)).sum())
        a,b=paired['qu33'],paired['qcredit']
        def flips(metric,tol=0.0):
            u=arr(a,metric);v=arr(b,metric)
            if tol=='rounding':
                return (u< -arr(a,'rounding_sensitivity'))&(v>arr(b,'rounding_sensitivity'))
            return (u< -tol)&(v>tol)
        U=flips('G_m');V=flips('G')
        test=lambda m:[i for i,t in zip(ids,m)if t]
        out.update(local_switch=test(U),KL_switch=test(V),joint_switch=test(U&V),
                  KL_switch_above_1e_minus4=test(flips('G',1.e-4)),joint_switch_above_1e_minus4=test(U&flips('G',1.e-4)),
                  local_deltaG=stats(arr(b,'G_m')-arr(a,'G_m'),ids,6))
        if env.get('incremental'):out['KL_switch_over_rounding']=test(flips('G','rounding'))
        if env['autonomous']:
            out['U_switch']=test(flips('G_U'))
            out['full_improved']={v:test(arr(points,'U_full_minus_C')>0)for v,points in paired.items()}
            out['full_worse']={v:test(arr(points,'U_full_minus_C')<0)for v,points in paired.items()}
        summary[job]=out
    return summary

def choices():
    out={}
    locked=load(R/'Forecast/forecast.lock.json')['rules']['cal']
    for v in locked:
        by=table_summary([r for r in tables if r['job']=='Truth'and r['part']=='dev' and r['version']==v])
        ids=list(by)
        a=np.array([z['g0']+z['G']for z in by.values()]);b=np.array([z['Rhat']for z in by.values()])
        k=np.array([z['g1']for z in by.values()])
        bad=(a<0)!=(k<0)
        bad_h=(a+b<0)!=(k<0)
        same=bad==bad_h
        m=locked[v]
        for key in ('g0','g1_CG','g1_CH'):
            assert m[key+'_choice']==int(m[key]<0)
        out[v]=dict(CG_fixed_by_H=int(sum(bad&~bad_h)),H_new_errors=int(sum(~bad&bad_h)),
            same=int(sum(same)),static_CG=m['g1_CG_choice'],static_CH=m['g1_CH_choice'],
            static_U_gain_second_column=stats([(m['g1_CG_choice']-m['g1_CH_choice'])*u['Uloss_g1'] for u in by.values()],ids,7))
    return out

ranks=[]
def final(truth):
    for path in sorted(R.glob('TraceInc*')):
        if (path/'env.json').exists():
            z=src(path.name)
            if z:add_trace(path.name,*z,truth)
    a,vmap=a_report()
    b=b_report()
    summary=dict(checks=checks,incomplete=skip,A=a,B=b,cross=cross_checks(vmap),local=local_rank(vmap),choice=choices())
    csvwrite('rank.csv',ranks)
    for fn,rows in [('tables.csv',tables),('arms.csv',arms),('diagnostics.csv',controls),
                  ('shape.csv',trace_rows),('shape_positions.csv',trace_states)]:
        csvwrite(fn,rows)
    for fn,obj in [('results.json',summary),('inputs.json',source_files)]:
        (HERE/fn).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf8')
    print('Verified jobs',len(jobs),'Skipped',skip,'Rows',len(tables),len(arms),len(controls),len(trace_rows))


def run():
    truth=independent_truth()
    for directory in sorted(R.glob('*')):
        name=directory.name
        if not (name.startswith(('A0','A1','A3','ASmoke','Lock','H4','HFree','Inc','EarlyLow')) and (directory/'env.json').exists()):continue
        if not load(directory/'env.json')['args'][0].startswith('a9'):continue
        raw=src(name)
        if raw:
            print('checked',name)
            read_case(name,*raw,truth)
    final(truth)
if __name__=="__main__":run()

