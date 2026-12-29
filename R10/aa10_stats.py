"""CPU-only A2 / A3 statistics for the 48 authorized DEV rows.
No implicit scoring, dynamic data discovery, or imports of any reference labels.
Call collect(score_id, manifest, tags='BENM', out=None) at the authorized scoring stage.
"""
import csv,hashlib,json,math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
import numpy as np
import aa10_audit as audit
import aa10_endpoint as ep
import aa10_report as report
if not __debug__:raise RuntimeError('Assertions required')
KEYS=('U','first','own','both','KL')
SEED=6122811
RATES=('1.25','1.5')
MODELS='BENM'
CELLS=('00','10','01','11')
ROUTES=('solo','batch17','native12','direct','split','shift','native8','nshift')
ZERO=1e-10


def _normalize(manifest):
    if not isinstance(manifest,dict):raise TypeError('Expected a verified map by old document index')
    out={}
    for i,x in manifest.items():
        idx=int(i)
        assert idx not in out
        out[idx]={'parent':x['parent'],'sha':x.get('sha',x.get('src')),'ids':x.get('qids',x.get('ids'))}
        assert isinstance(out[idx]['ids'],(list,tuple))and len(out[idx]['ids'])==2
        out[idx]['ids']=list(out[idx]['ids'])
    return out


def _score(y,q,score_id):
    val=ep._quality(y,q,score_id)
    assert len(y['kl'])==2 and min(y['kl'])>=-1e-6 and math.isfinite(sum(y['kl']))
    return val


def _first(x,y):
    def find(k):
        u,v=x[k],y[k]
        if u['ids']==v['ids']and u['eos']==v['eos']:return None
        return next((j for j,(a,b)in enumerate(zip(u['ids'],v['ids']))if a!=b),
                    min(len(u['ids']),len(v['ids'])))
    return dict(first=find('first'),own=find('own'),own_same_prompt=x['first']['text']==y['first']['text'])


def _buyer(files,tag,rate):
    J,F=(files[k+'_LS']['layout']for k in ('J','F'))
    assert len(J)==len(F)
    assert all(len(t)==2 and all(isinstance(v,int)and 1<=v<=5 for v in t)for t in J+F)
    G={'B':[4,9,14],'E':[5,11,17,23],'N':[4,9,14,19],'M':[4,9,14,19]}[tag]
    R=[s for s in G if J[s][0]==1 and F[s][0]>=2]
    net=[sum(b)-sum(a)for a,b in zip(J,F)]
    side=[s for s,(a,b)in enumerate(zip(J,F))if a!=b and not net[s]]
    if rate=='1.25':
        assert R=={'B':[4,9],'E':[5,11,17],'N':[4,9],'M':[4,9]}[tag]
        if tag in 'BM':
            add=[[F[i][0]if i in R else j[0],j[1]]for i,j in enumerate(J)]
            rest=[[J[i][0]if i in R else f[0],f[1]]for i,f in enumerate(F)]
            for name in ('LS','IP'):
                assert files['addK_'+name]['layout']==add and files['rest_'+name]['layout']==rest
    return dict(R=R,inflow=[i for i,n in enumerate(net)if n>0],outflow=[i for i,n in enumerate(net)if n<0],
                internal=side,J=J,F=F,same_layout=J==F)


def _packet_check(row,rate,tag):
    # Physical charge for each source and archive header, independently of the sender's calculator.
    L,H,S,G,global_dim={'B':(35,1,15,[4,9,14],512),'E':(42,2,24,[5,11,17,23],512),
        'M':(35,2,20,[4,9,14,19],256),'N':(30,2,20,[4,9,14,19],256)}[tag]
    N,s=row['N'],row['s']
    ds=[global_dim if i in G else 256 for i in range(S)]
    cap=int(2*float(rate)*sum(ds)/min(ds))
    for label,rec in row['results'][rate]['files'].items():
        assert len(rec['layout'])==S and rec['header']==4*(8+L+5*S)
        cost=[];units=0
        for d,(k,v)in zip(ds,rec['layout']):
            assert 1<=k<=5 and 1<=v<=5 and N*d%8==0
            units+=d//min(ds)*(k+v)
            cost.append(4*H*d*s+H*(4*d+4*N+N*d*(k+v)//8))
        assert rec['by_source']==cost and rec['bytes']==rec['header']+sum(cost)
        assert rec['cap']==units
        if label.startswith(('J_','F_')):assert units==cap


def _file_views(rate,item,tag):
    files=item['files'];names=item['names'];batches=item['batches']
    assert set(files)==set(names)
    mapping={}
    for j,b in enumerate(batches):
        assert b['batch']==17
        for name in b['names']:
            assert name not in mapping
            mapping[name]=[j,int(b['maxlen'])]
    assert set(mapping)==set(names.values())
    for label,alias in names.items():
        assert files[label]['sha']==files[alias]['sha']and files[label]['bytes']==files[alias]['bytes']
        assert item['answers'][label]==item['answers'][alias]
        assert (files[label]['rule']=='CONST12')==(files[alias]['rule']=='CONST12')
        if label.startswith(('J_','F_')):
            assert files[label]['layout']==files[label[0]+'_LS']['layout']
    base=files['J_LS']['bytes']
    assert all(v['bytes']==base for key,v in files.items()if key.startswith(('J_','F_')))
    for t in ('LS','IP'):
        if 'addK_'+t in files:
            assert files['addK_'+t]['bytes']+files['rest_'+t]['bytes']==2*base
    return _buyer(files,tag,rate),{k:dict(bytes=v['bytes'],file_sha=v['sha'],rule=v['rule'],
                              alias=names[k],batch=mapping[names[k]][0],second_width=mapping[names[k]][1])
                              for k,v in files.items()}


def _gain(v,k):
    return float(v[k])*(-1 if k=='KL'else 1)


def _interaction(x):
    z=ep._effect(x)
    return dict(**{'D'+k:x[k]for k in CELLS},**z)


def effects(scores,rule_map):
    """Each raw effect is oriented so higher utility is better. KL effects use negative KL."""
    data={}
    for metric in KEYS:
        out={}
        def delta(route,key):
            return _gain(scores[route]['F_'+key],metric)-_gain(scores[route]['J_'+key],metric)
        for route in ROUTES:
            if route not in scores:continue
            if route in ('split','shift','nshift'):
                u=_interaction({cell:delta(route,cell)for cell in CELLS})
                u['I_minus_solo']=u['I']-out['solo']['I']
                u['I_minus_batch']=u['I']-out['native8'if route=='nshift'else'native12']['I']
            else:
                d0=delta(route,'LS');d1=delta(route,'IP')
                u=dict(D00=d0,D11=d1,I=d0-d1)
                for b in ('J','F'):
                    u[b+'_IP_gain']=_gain(scores[route][b+'_IP'],metric)-_gain(scores[route][b+'_LS'],metric)
                assert abs(u['I']-(u['J_IP_gain']-u['F_IP_gain']))<1e-8
                if route=='batch17':
                    for label,name in rule_map.items():
                        u['D_'+label]=delta(route,name)
                        u['I_LS_vs_'+label]=d0-u['D_'+label]
                    u['I_minus_solo']=u['I']-out['solo']['I']
            out[route]=u
        bat=scores['batch17']
        def pay(k):return _gain(bat[k],metric)
        if 'J_R'in bat:
            z=_interaction({k:delta('batch17',lab)for k,lab in zip(CELLS,('LS','R','OTHER','IP'))})
            g={'B'+k:z['D'+k]for k in CELLS}
            g.update(R_direct=z['D00']-z['D10'],other_direct=z['D00']-z['D01'],
                  R_minus_other=z['H'],R_average=z['C_alpha'],other_average=z['C_m'],I=z['I'],
                  nonadd=z['nonadd'])
            for arm in ('J','F'):
                for action in ('R','OTHER','IP'):
                    g[arm+'_'+action+'_gain']=pay(arm+'_'+action)-pay(arm+'_LS')
            assert abs(g['R_average']+g['other_average']-out['batch17']['I'])<1e-8
            out['A3']=g
        if 'addK_LS'in bat:
            for t in ('LS','IP'):
                j,a,b,f=[pay(k+'_'+t)for k in ('J','addK','rest','F')]
                u=dict(add_alone=a-j,rest_alone=b-j,full=f-j,add_given_rest=f-b,
                    rest_given_add=f-a,nonadd=f-a-b+j,add_average=.5*(a-j+f-b),rest_average=.5*(b-j+f-a))
                assert abs(u['add_average']+u['rest_average']-u['full'])<1.e-8
                out['fund_'+t]=u
            out['fund_LS_minus_IP']={k:v-out['fund_IP'][k]for k,v in out['fund_LS'].items()}
            assert abs(out['fund_LS_minus_IP']['full']-out['batch17']['I'])<1.e-8
        data[metric]=out
    return data


def _one(row,tag,rate,score_id,proof):
    item=row['results'][rate]
    q=row['qids']
    _packet_check(row,rate,tag)
    buyer,files=_file_views(rate,item,tag)
    scores={'batch17':{}}
    raw={'batch17':item['answers']}
    for key,a in raw['batch17'].items():
        assert a['hist'][0]==row['hist'][0]
        scores['batch17'][key]=_score(a,q,score_id)
    def write(route,key,v,score):
        scores.setdefault(route,{})[key]=score
        raw.setdefault(route,{})[key]=v
    if 'a'in item:
        assert proof and proof['index']==row['index']and proof['src']==row['src']
        for layout in ('J','F'):
            vv=proof['scored']['layouts'][layout]['scores']
            for n in ('a','nshift'):
                src=item[n]['layouts'][layout]['answers']
                for lab in ('LS','IP'):
                    suffix='0'if lab=='LS'else '1'
                    for prefix in (('native','direct','solo')if n=='a'else ('native',)):
                        arm=prefix+suffix
                        route='native12'if prefix=='native'and n=='a'else'native8'if prefix=='native'else prefix
                        write(route,layout+'_'+lab,src[arm],vv['nbase'+suffix if route=='native8'else arm])
                for route in (('split','shift')if n=='a'else ('nshift',)):
                    for cell in CELLS:
                        write(route,layout+'_'+cell,src[route+cell],vv[route+cell])
    else:
        assert tag in 'EN'and rate=='1.5'
        for name,ans in item['single'].items():write('solo',name,ans,_score(ans,q,score_id))
    rules={k:k for k in ('NORM','IP12','CONST12')}
    lam=next(k[2:]for k in files if k.startswith('J_L')and k!='J_LS')
    rules['lambda']=lam
    forks={}
    for route,group in raw.items():
        arms=sorted(k[2:] for k in group if k.startswith('J_'))
        forks[route]={k:_first(group['J_'+k],group['F_'+k])for k in arms}
    bt=raw['batch17'];fees={}
    for label in ('LS','IP'):
        fees[label]={k:files[k+'_'+label]['bytes']for k in ('J','F','addK','rest')if k+'_'+label in files}
    forks['solo_vs_batch17']={k:_first(v,bt[k])for k,v in raw['solo'].items()}
    eff=effects(scores,rules)
    if proof:
        for route,t in [('solo','solo'),('native12','native'),('native8','nbase'),('direct','direct'),
                        ('split','split'),('shift','shift'),('nshift','nshift')]:
            for metric in KEYS:
                for k,v in proof['scored']['effects'][metric][t].items():
                    assert abs(eff[metric][route][k]-v)<1e-8,(metric,route,k)
    return dict(tag=tag,rate=rate,slot=row['j'],batch='DEV2'if row['j']<24 else'DEV1',index=row['index'],
        sha=row['src'],buyer=buyer,files=files,fees=fees,lambda_rule=lam,arms=scores,
        forks=forks,effects=eff)


def _read(tag,manifest,score_id,stage):
    panel=audit.collect(stage,tag,score_id,manifest)
    if not panel['complete']:raise ValueError(f'incomplete {stage}{tag}, missing slots {panel["missing"]}')
    rows=[]
    for j in range(48):
        raw=audit._path(stage,tag,j).read_bytes()
        row=json.loads(raw);idx=row['index']
        assert row['j']==j and row['src']==manifest[idx]['sha']and row['qids']==manifest[idx]['ids']
        for rate in RATES:
            proof=panel['groups'].get('results/'+rate+'/a')
            proof=proof['pages'][j]if proof else None
            if proof:assert proof['sha']==hashlib.sha256(raw).hexdigest()
            record=_one(row,tag,rate,score_id,proof)
            record.update(parent=manifest[idx]['parent'],record_sha=hashlib.sha256(raw).hexdigest())
            rows.append(record)
    return panel,rows


@lru_cache(None)
def _weights(n):
    # Draw exactly the same parent ids for every statistic, then compress identical draws.
    z=np.random.default_rng(SEED).integers(n,size=(50000,n))
    w=np.bincount((z+n*np.arange(len(z))[:,None]).ravel(),minlength=len(z)*n).reshape(-1,n)
    return w.astype(float)/n


def _stats(xs,ids,names,labels):
    # xs shape [model,page,contrast]. Each model contributes its full paired contrast.
    assert np.isfinite(xs).all()and xs.shape==(len(names),len(ids),len(labels))
    avg=xs.mean(0);out={}
    hi=avg.mean(0)
    loo=(avg.sum(0)-avg)/(len(ids)-1)
    bounds=np.full((4,len(labels)),np.nan)
    variable=np.flatnonzero(np.ptp(avg,axis=0)>0)
    for chunk in range(0,len(variable),96):
        j=variable[chunk:chunk+96]
        boot=_weights(len(ids))@avg[:,j]
        bounds[:,j]=np.quantile(boot,[.025,.975,.025/4,1-.025/4],axis=0)
    for j,label in enumerate(labels):
        z=avg[:,j];hits=int((z>ZERO).sum());losses=int((z< -ZERO).sum())
        q=bounds[:,j].tolist()if np.isfinite(bounds[0,j])else [float(hi[j])]*4
        out[label]=dict(n=len(ids),mean=float(hi[j]),median=float(np.median(z)),lo=q[0],hi=q[1],
               family_lo=q[2],family_hi=q[3],wins=hits,losses=losses,ties=len(ids)-hits-losses,
               drop_page_min=float(loo[:,j].min()),drop_page_max=float(loo[:,j].max()),
               drop_page_min_at=ids[int(loo[:,j].argmin())],drop_page_max_at=ids[int(loo[:,j].argmax())],
               drop_model={m:float(np.delete(xs[:,:,j],r,axis=0).mean())for r,m in enumerate(names)}if len(names)>1 else {})
    return out


def _aggregate(pack,names,slotids):
    """Model first, then paired parent. All panels stay complete and in the same frozen order."""
    panel=[[pack[m][i]for i in slotids]for m in names]
    ids=[r['index']for r in panel[0]]
    assert len(ids)==len(set(ids))
    assert all([r['index']for r in rr]==ids for rr in panel)
    routes=sorted(set.intersection(*(set(v[0]['effects']['U'])for v in panel)))
    labels=[]
    for k in routes:
        for name in panel[0][0]['effects']['U'][k]:
            labels.append((k,name))
    ans=dict(n=len(ids),models=names,indices=ids,by_metric={},arm_means={})
    for metric in KEYS:
        # Bootstrap all U decompositions. For secondary metrics restrict the interval columns.
        selected=[(k,z)for k,z in labels if metric=='U'or z in ('I','H','R_minus_other','C_alpha','C_m','full')]
        arr=np.array([[[x['effects'][metric][k][z]for k,z in selected]for x in mm]for mm in panel])
        grouped={}
        for (k,z),v in _stats(arr,ids,names,selected).items():grouped.setdefault(k,{})[z]=v
        if metric=='U':
            for k in ('split','shift','nshift'):
                if k in grouped:
                    q=grouped[k]
                    q['closer_means']=abs(q['D01']['mean']-q['D11']['mean'])-abs(q['D10']['mean']-q['D11']['mean'])
        ans['by_metric'][metric]=grouped
    for route in sorted(set.intersection(*(set(v[0]['arms'])for v in panel))):
        arm_names=set.intersection(*(set(p['arms'][route])for mm in panel for p in mm))
        ans['arm_means'][route]={a:{k:mean(float(p['arms'][route][a][k])for mm in panel for p in mm)
                       for k in (*KEYS,'KL_first','KL_fixed','first_cut','own_cut')}for a in sorted(arm_names)}
    return ans


def _route_status(proofs,tag,rate):
    g=proofs[tag]['groups'].get('results/'+rate+'/a')
    if not g:return dict(available=False)
    u=g['graded'];z=u['layouts']
    def pass_status(groups):
        return all(k=='CLOSED_NATIVE'for k in groups)
    return dict(available=True,main=pass_status([v['status']for v in z.values()]),
        nshift=pass_status([v['nshift']['status']for v in z.values()]),
        strict=pass_status([v['nshift']['strict_combined']for v in z.values()]),
        direction_agrees=u['direction_agrees'],layouts=z)


def _index(rows,tags):
    grouped={}
    for rate in RATES:
        group={}
        for tag in tags:
            each=[r for r in rows if r['tag']==tag and r['rate']==rate]
            assert len(each)==48 and [r['slot']for r in each]==list(range(48))
            assert len({r['parent']for r in each})==48 and len({r['sha']for r in each})==48
            assert len({r['lambda_rule']for r in each})==1
            assert all(r['buyer']==each[0]['buyer'] for r in each)
            group[tag]=each
        grouped[rate]=group
    for j in range(48):
        assert len({(v[j]['parent'],v[j]['sha'],v[j]['index'])for p in grouped.values()for v in p.values()})==1
    return grouped


def _groups(tags):
    for label,keys in [('ALL',MODELS),('BE','BE'),('NM','NM'),('BM','BM')]+[(m,m)for m in MODELS]:
        if set(keys)<=set(tags):yield label,keys


def _fees(points):
    info=dict(buyer=points[0]['buyer'],lambda_rule=points[0]['lambda_rule'],cost={},sensitivity={})
    for t,names in points[0]['fees'].items():
        info['cost'][t]={}
        for k in names:
            v=[p['fees'][t][k]for p in points]
            info['cost'][t][k]=dict(mean=mean(v),min=min(v),max=max(v))
    for phase in ('first','own'):
        info['sensitivity'][phase]={k:sum(p['forks']['solo_vs_batch17'][k][phase]is not None for p in points)
                     for k in points[0]['forks']['solo_vs_batch17']}
    for sub,keys in [('native',['J_LS','F_LS','J_IP','F_IP']),
                    ('A3',['J_R','F_R','J_OTHER','F_OTHER','J_LS','F_LS','J_IP','F_IP']),
                    ('fund',[a+'_'+m for a in ('J','F','rest','addK')for m in ('LS','IP')])]:
        if set(keys)<=set(points[0]['files']):
            info[sub+'_mixed_batch_pages']=sum(len({p['files'][k]['batch']for k in keys})>1 for p in points)
            info[sub+'_mixed_padding_pages']=sum(len({p['files'][k]['second_width']for k in keys})>1 for p in points)
    return info


def _decision(out):
    d=dict(scope='development_only')
    rates=out['stats']['1.25']
    if 'ALL'in rates['DEV']:
        i=rates['DEV']['ALL']['by_metric']['U']['solo']['I']
        d.update(I=i,I_signal=i['mean']>=5 and i['family_lo']>0,
                 I_batches={k:rates[k]['ALL']['by_metric']['U']['solo']['I']['mean']for k in ('DEV2','DEV1')})
    if 'BE'in rates['DEV']:
        status=out['endpoints']['1.25']
        closed=all(status[x]['main']for x in 'BE')
        strict=all(status[x]['strict']for x in 'BE')
        g=rates['DEV']['BE']['by_metric']['U']
        flags={}
        for variant in ('split','shift','nshift'):
            v=g[variant]
            flags[variant]=dict(H=v['H'],C_alpha=v['C_alpha']['mean'],C_m=v['C_m']['mean'],
                closer_means=v['closer_means'],closer_pages=v['closer']['mean'],
                direction_thresholds=v['H']['family_lo']>0 and v['C_alpha']['mean']>0 and v['closer_means']>0)
        d.update(H_BE=flags,H_native_identified=closed,H_all_three_identified=strict,
           H_signal=closed and all(flags[x]['direction_thresholds']for x in ('split','shift')),
           H_all_three_signal=strict and all(v['direction_thresholds']for v in flags.values()))
    if set(out['tags'])==set(MODELS):
        d['four_model_mechanism_allowed']=all(out['endpoints']['1.25'][m]['main']for m in MODELS)
    return d


def analyze(rows,panels,tags):
    tags=''.join(m for m in MODELS if m in tags)
    full=_index(rows,tags)
    out=dict(tags=tags,seed=SEED,resamples=50000,family=4,
             notes='Higher is better. All KL contrasts are on negative KL. Primary I is single native. Supplementary arms descriptive.',
             stats={},fees={},endpoints={})
    for rate in RATES:
        out['fees'][rate]={tag:_fees(full[rate][tag])for tag in tags}
        ep_grade={tag:_route_status(panels,tag,rate)for tag in tags}
        out['endpoints'][rate]=ep_grade
        rate_rows={}
        for section,inds in [('DEV',range(48)),('DEV2',range(24)),('DEV1',range(24,48))]:
            rate_rows[section]={}
            for label,models in _groups(tags):
                p=_aggregate(full[rate],models,inds)
                all_native=all(ep_grade[m].get('main')for m in models)
                p['mechanism_eligible']=all_native
                # Do not pool unidentified whole-family mechanisms. Keep fixed BE diagnostics.
                if label=='ALL' and not all_native:
                    for k in ('split','shift','nshift'):
                        for metric in KEYS:p['by_metric'][metric].pop(k,None)
                        p['arm_means'].pop(k,None)
                rate_rows[section][label]=p
        out['stats'][rate]=rate_rows
    out['decision']=_decision(out)
    return out


def _v(x):return '—' if x is None else f"{x:.4f}"
def _ci(x):return f"{_v(x['mean'])} [{_v(x['family_lo'])}, {_v(x['family_hi'])}]"


def markdown(o):
    text=['# A2 与 A3 预定比较','',
      '以父文档为单位，先在各检查点内作差，再按固定模型等权平均。首批旧页 DEV1 和第二批旧页 DEV2 分开列出。单条原生与不同批形状不拼接。区间按 50,000 次配对重抽，两端分位数 0.025/4 和 1−0.025/4。除预定 I 与 H 外，其他比较为描述性诊断。','']
    d=o['decision']
    if 'I'in d:
        text+=['四模型单条原生 I 为 '+_ci(d['I'])+'，'+('达到'if d['I_signal']else'未达到')+'开发信号门槛。','']
    if 'H_BE'in d:
        text+=['预定 B/E 的主双实现'+('通过原生闭合检查'if d['H_native_identified']else'未识别原生机制，以下重建结果只作诊断')+
          '。附加逐头偏置与两条主路径联合检查'+('通过'if d['H_all_three_identified']else'未通过')+'。','']
    text+=['## I 与 H','',
       '|净位|批次|检查点|单条 I|17 槽 I|split H|shift H|nshift H|',
       '|---|---|---|---|---|---|---|---|']
    for rate,q in o['stats'].items():
        for batch,groups in q.items():
            for name,g in groups.items():
                x=g['by_metric']['U']
                h=[_ci(x[k]['H'])if k in x else '—'for k in ('split','shift','nshift')]
                text.append('|'+ '|'.join([rate,batch,name,_ci(x['solo']['I']),_ci(x['batch17']['I']),*h])+'|')
    text+=['','## B/E 的分摊与过冲','',
           '|净位|路径|D00|D10|D01|D11|I|H|总量贡献|内容贡献|非加性|页内接近差|总体接近差|',
           '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for rate,q in o['stats'].items():
        if 'BE'not in q['DEV']:continue
        for route,r in q['DEV']['BE']['by_metric']['U'].items():
            if route not in ('split','shift','nshift'):continue
            terms=[_v(r[k]['mean'])for k in ('D00','D10','D01','D11','I','H','C_alpha','C_m','nonadd','closer')]
            text.append('|'+ '|'.join([rate,route,*terms,_v(r['closer_means'])])+'|')
    text+=['','## A3 接收组与其余源','',
           'R 只由原 J、F 的位数变化确定。按同一 17 槽部署协议计算。最后两项为两种次序的平均贡献。','',
           '|检查点|B00|B10|B01|B11|只校正 R|只校正其余|R 减其余|R 平均|其余平均|',
           '|---|---|---|---|---|---|---|---|---|---|']
    for key,g in o['stats']['1.25']['DEV'].items():
        u=g['by_metric']['U']['A3']
        terms=[_v(u[k]['mean'])for k in ('B00','B10','B01','B11','R_direct','other_direct')]
        text.append('|'+ '|'.join([key,*terms,_ci(u['R_minus_other']),_v(u['R_average']['mean']),_v(u['other_average']['mean'])])+'|')
    text+=['','## B 与 M 的供款隔离','',
         '只增 K 和只改其余布局的真实字节不同，单独干预只作解释。','',
         '|模型|读取|J 字节|只增 K 字节|其余字节|F 字节|只增 K|只改其余|F−J|非加性|',
         '|---|---|---|---|---|---|---|---|---|---|']
    for m in 'BM':
        if m not in o['tags']:continue
        for t in ('LS','IP'):
            g=o['stats']['1.25']['DEV'][m]['by_metric']['U']['fund_'+t]
            fees=o['fees']['1.25'][m]['cost'][t]
            text.append('|'+ '|'.join([m,t,*[_v(fees[k]['mean'])for k in ('J','addK','rest','F')],
                         *[_v(g[k]['mean'])for k in ('add_alone','rest_alone','full','nonadd')]])+'|')
    text+=['','单条和组内序列差异、假干预、逐层定位及匹配内核见 endpoint.zh.md。分模型删页和去模型结果见 effects.csv。各条件的逐页得分、解码历史分歧和实际费用见 rows.json。各模型背景不同，不能把跨检查点差异直接归因于共享机制。']
    return '\n'.join(text)+'\n'


def _dest(folder):
    root=audit.HERE
    x=Path(folder)
    if not x.is_absolute():x=root/x
    if '..'in x.parts or not x.is_relative_to(root) or x==root:raise ValueError('output outside R10')
    if x.resolve(strict=False)!=x or any(p.is_symlink()or getattr(p,'is_junction',lambda:False)()for p in [x,*x.parents]):
        raise ValueError('redirected output')
    if x.exists():raise FileExistsError(x)
    return x


def save(out,stats,rows,panels):
    d=_dest(out)
    summary=markdown(stats);trace=report.render(list(panels.values()))
    prepared={'summary.zh.md':summary,'endpoint.zh.md':trace,
              'stats.json':json.dumps(stats,ensure_ascii=False,indent=1,allow_nan=False),
              'rows.json':json.dumps(rows,ensure_ascii=False,separators=(',',':'),allow_nan=False)}
    d.mkdir(parents=True,exist_ok=False)
    for name,body in prepared.items():
        with (d/name).open('x',encoding='utf-8')as f:f.write(body)
    fields=['rate','sample','group','metric','route','contrast','n','mean','median','lo','hi','family_lo','family_hi',
            'wins','losses','ties','drop_page_min','drop_page_min_at','drop_page_max','drop_page_max_at','drop_model']
    with (d/'effects.csv').open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for rate,sub in stats['stats'].items():
            for sample,group in sub.items():
                for name,record in group.items():
                    for metric,items in record['by_metric'].items():
                        for route,z in items.items():
                            for key,value in z.items():
                                r=dict(value)if isinstance(value,dict)else {'mean':value}
                                if 'drop_model'in r:r['drop_model']=json.dumps(r['drop_model'],sort_keys=True)
                                w.writerow(dict(rate=rate,sample=sample,group=name,metric=metric,route=route,contrast=key,**r))


def collect(score_id,manifest,tags=MODELS,out=None,*,stage='Second'):
    """No default scorer. Manifest maps dialog index to {sha,parent,qids}. Explicit run only."""
    if not callable(score_id):raise TypeError('supply authorized score_id(qid, text) only after opening scores')
    if stage not in ('Mech','Second'):raise ValueError('unapproved stage')
    if not tags or not set(tags)<=set(MODELS)or len(tags)!=len(set(tags)):raise ValueError('invalid checkpoints')
    if out is not None:_dest(out)
    manifest=_normalize(manifest)
    panels={};rows=[]
    for tag in tags:
        panels[tag],points=_read(tag,manifest,score_id,stage)
        rows.extend(points)
    output=analyze(rows,panels,tags)
    output['stage']=stage
    output['manifest_sha']=hashlib.sha256(json.dumps(manifest,separators=(',',':'),sort_keys=True).encode()).hexdigest()
    if out is not None:save(out,output,rows,panels)
    return output

