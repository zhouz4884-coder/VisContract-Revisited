"""Independent repair audit. Reads only exact numbered Fix and same-ordinal Second JSON files.
No implicit task labels, no automatic scoring. The CLI never scores.
"""
from pathlib import Path
from statistics import mean
import argparse,hashlib,json,csv,math
import numpy as np
import aa10_audit as audit
import aa10_stats as stats
import aa10_endpoint as ep
if not __debug__:raise RuntimeError("Assertions required")

CELLS=('00','10','01','11')
METHODS=('residual','nshift')
NAMES=('native0','native1','sham0','sham1')+tuple(k+t for k in METHODS for t in CELLS)
MODELS='BENM'
ENDPOINTS=('native','sham','residual','nshift')
REPAIR_SHA='e053bec9ae8ecaaef739c01119feea1a63a573ce8a050fa8433bcf26e03e834c'


def _path(tag,j):
    if tag not in tuple(MODELS)or type(j)is not int or j not in range(48):raise ValueError('outside fixed R10 scope')
    f=audit.HERE/'results'/('Fix'+tag)/f'i{j:04d}.json'
    if f.resolve(strict=False)!=f or any(q.is_symlink()or getattr(q,'is_junction',lambda:False)()for q in (f,*f.parents)):
        raise ValueError('redirected result path')
    return f


def _seq(left,right):
    q=audit._diff(left,right)
    return dict(same=not q and left['history']==right['history'],differences=q,own_input=left['history']==right['history'])


def _audit_layout(tag,z,old):
    ds=z['diagnostics'];ans=z['answers']
    assert list(z['names'])==list(NAMES) and set(ans)==set(NAMES)==set(ds['roles'])
    assert z['sources']==old['sources'] and z['readers']==old['readers']
    alias={k:dict(v,H=v['heads'])for k,v in ds['reads'].items()}
    sign=audit._physical(tag,'all',{'diagnostics':{'reads':alias},'sources':z['sources'],'readers':z['readers']})
    assert all(d['mask']=='bf16'for d in ds['reads'].values())
    comparison={}
    for k,v in ans.items():
        assert v['first']is not None and v['own']is not None
        for phase in ('first','fixed','own'):
            x=v['sequence'][phase];ids=x['ids']
            assert x['length']==x['width'] and len(ids)==len(x['margins']) and 1<=len(ids)<=24
            if phase=='fixed':assert len(ids)==1
            else:
                q=v[phase];assert len(ids)==len(q['ids'])+int(q['eos'])and ids[:len(q['ids'])]==q['ids']
                assert q['eos'] or len(ids)==24
        role=ds['roles'][k]
        calls=sum(len(v['sequence'][p]['ids'])for p in ('first','fixed','own'))*len(z['readers'])
        assert role['calls']==calls,(k,calls,role['calls'])
        assert all(math.isfinite(vv)for vv in role['maxima'].values())
        assert len(role['heads'])==2*len(z['readers'])
    for bit in '01':
        u='native'+bit
        for key in ('sham'+bit,'residual'+bit*2,'nshift'+bit*2):
            name=u+'__'+key
            joint=z['compare'][name];pair=_seq(ans[u],ans[key])
            for phase,data in joint.items():
                assert data['same_sequence']==(ans[u]['sequence'][phase]['ids']==ans[key]['sequence'][phase]['ids'])
                if data['common_history']:assert data['common_max']==max(data['logit_differences'])
            pair.update(max_logit=max(v['common_max']for v in joint.values()if v['common_history']),
               exact_logits=all(v['common_history']and v['common_max']==0. for v in joint.values()),
               kl_gap=max(abs(x-y)for x,y in zip(ans[u]['kl'],ans[key]['kl'])))
            comparison[name]=pair
        before=old['answers']['solo'+bit]
        stable=_seq(before,ans[u])
        stable.update(kl_gap=max(abs(x-y)for x,y in zip(before['kl'],ans[u]['kl'])))
        comparison['prior_solo'+bit+'__'+u]=stable
    maxima=ds['maxima']
    self_fail=[]
    for k in ('native0','native1','sham0','sham1','residual00','residual11','nshift00','nshift11'):
        role=ds['roles'][k];t=role['maxima']
        zero=all(t[field]==0 for field in ('delta_alpha','residual_step','bias','residual_cast','nshift_step'))
        if not zero or not role['self_control']:self_fail.append(k)
    nohook=z.get('nohook')
    ok_off=nohook is not None and all(v['first']and v['fixed']and v['own']and v['same_width']and v['kl_max']<=1e-10
                                    for v in nohook.values())and set(nohook)=={'native0','native1'}
    numeric=not self_fail and ds['local_ok']and maxima['identity_ratio']<=1 and maxima['ratio']<=1
    shams=all(comparison['native'+b+'__sham'+b]['same'] and comparison['native'+b+'__sham'+b]['exact_logits']for b in '01')
    old_ok=all(comparison['prior_solo'+b+'__native'+b]['same']for b in '01')
    closure={m:all(comparison['native'+b+'__'+m+b*2]['same']for b in '01')for m in METHODS}
    # Distinguish actual perturbation at mixed cells from the zero-effect control rows.
    counts={k:{field:ds['roles'][k]['maxima'][field]for field in ('requested_heads','residual_written_heads',
                 'nshift_written_heads','valid_heads','residual_step','residual_cast','nshift_step')}
            for k in ('residual10','residual01','nshift10','nshift01')}
    forks={t:_seq(ans['residual'+t],ans['nshift'+t])for t in CELLS}
    fp64=[np.array(head,dtype=float)for r in ds['roles'].values()for _,head in r['fp64']]
    return dict(map=sign,local=numeric,sham=shams,old=old_ok,closure=closure,control_fail=self_fail,maxima=maxima,
                pairs=comparison,mixed=counts,mixed_pairs=forks,nohook=(ok_off if nohook is not None else None),
                fp64_max=np.stack(fp64).max((0,1)).tolist()if fp64 else None)


def verify_record(row,old,tag,rate):
    """Only numerical identity, token sequences, roles, and file linkage. No scoring."""
    assert row['src']==old['src']and row['index']==old['index']and row['qids']==old['qids']
    assert row['hist']==old['hist']and row['j']==old['j']
    pack=row['results'][rate];prior=old['results'][rate]
    assert pack['scope']=='all'and pack['S']==1 and pack['mask_dtype']=='bf16'and not pack['probe']
    assert pack['common']==row['hist']==prior['a']['common']and set(pack['layouts'])=={'J','F'}
    assert pack['audit']==prior['a']['audit']
    stats._packet_check(old,rate,tag)
    layout={}
    for label in ('J','F'):
        a=pack['layouts'][label]
        layout[label]=_audit_layout(tag,a,prior['a']['layouts'][label])
        assert (layout[label]['nohook']is not None)==pack['audit']
    charges=[prior['files'][l+'_'+m]['bytes']for l in 'JF'for m in ('LS','IP')]
    assert min(charges)==max(charges)
    return dict(tag=tag,rate=rate,previous_record=row['previous_record'],index=row['index'],slot=row['j'],
                sha=row['src'],layouts=layout,bytes=charges[0],probe=pack['probe'],
                audit=pack['audit'],seconds_all_rates=row['sec'],peak_all_rates=row['peak'])


def _scores(checked,row,rate,score_id):
    raw=row['results'][rate]['layouts']
    by={}
    for l in 'JF':
        ans=raw[l]['answers']
        by[l]={k:stats._score(v,row['qids'],score_id)for k,v in ans.items()}
        status=checked['layouts'][l]
        status['scores_equal']={route:all(
            by[l]['native'+b]['U']==by[l][route+(b if route=='sham'else b+b)]['U']for b in '01')
            for route in ('sham',*METHODS)}
    effects={}
    for metric in stats.KEYS:
        def d(arm):return stats._gain(by['F'][arm],metric)-stats._gain(by['J'][arm],metric)
        a,b=d('native0'),d('native1')
        e=dict(native=dict(D00=a,D11=b,I=a-b))
        for route in METHODS:
            t=stats._interaction({k:d(route+k)for k in CELLS})
            t['I_minus_native']=t['I']-e['native']['I']
            e[route]=t
        e['implementation_gap']={k:e['residual'][k]-e['nshift'][k]for k in ('D00','D10','D01','D11','I','H','C_alpha','C_m')}
        effects[metric]=e
    checked['arms']={r:{l+'_'+k:v for l in 'JF'for k,v in by[l].items()if k.startswith(r)}
                       for r in ('native','sham',*METHODS)}
    checked['effects']=effects


def _stratum(z,layout):
    pa=[r['layouts'][layout]for r in z]
    ix=[r['index']for r in z]
    def indices(labels):return [j for j,t in zip(ix,labels)if t]
    missing={k:indices([not p[k]for p in pa])for k in ('local','old','sham')}
    off=indices([p['nohook']is not None for p in pa])
    missing['nohook']=indices([p['nohook']is False for p in pa])
    failures={}
    for name in pa[0]['pairs']:
        vals=[p['pairs'][name]for p in pa]
        bad=indices([not t['same']for t in vals])
        badlog=indices([not t.get('exact_logits',True)for t in vals])
        failures[name]=dict(forks=bad,fraction=len(bad)/len(z),nonexact_logit_pages=badlog,
            max_logit=max((t['max_logit']for t in vals if 'max_logit'in t),default=None),
            largest_KL_gap=max(t['kl_gap']for t in vals))
    same_scores={route:indices([not p['scores_equal'][route]for p in pa])for route in ('sham',*METHODS)}if 'scores_equal'in pa[0]else None
    local=all(not vals for vals in missing.values())and bool(off)
    seq={m:indices([not p['closure'][m]for p in pa])for m in METHODS}
    ok=local and all(not vals for vals in seq.values())
    controls={k:max(p['maxima'][k]for p in pa)for k in pa[0]['maxima']}
    mixed={}
    for key in pa[0]['mixed']:
        values=[p['mixed'][key]for p in pa]
        mixed[key]={f:(sum if f.endswith('_heads')else max)(r[f]for r in values) for f in values[0]}
        mixed[key]['no_action_pages']=indices([not r['requested_heads']for r in values])
    return dict(n=len(z),failures=missing,nohook_checked=off,paired=failures,
                maximum=controls,failed_U=same_scores,sequence_ok=ok,sequence_fail=seq,
                mixed=mixed,upper_precision=np.max([p['fp64_max']for p in pa if p['fp64_max']],axis=0).tolist()
                if any(p['fp64_max']for p in pa)else None,
                between_paths={t:indices([not p['mixed_pairs'][t]['same']for p in pa])for t in CELLS})


def _grade(rows,complete):
    result={g:_stratum(rows,g)for g in 'JF'}
    scored='effects'in rows[0]
    hdr=dict(n=len(rows),complete=complete,layouts=result,scored=scored)
    if scored:
        values={k:mean(r['effects']['U'][k]['H']for r in rows)for k in METHODS}
        sv=lambda v:int(v>1.e-10)-int(v< -1.e-10)
        agree=sv(values['residual'])==sv(values['nshift'])
        hdr.update(H=values,direction_agrees=agree,both_zero=all(sv(x)==0 for x in values.values()))
    for v in result.values():
        if not scored or not complete:v['status']='PENDING'
        elif v['sequence_ok']and not any(v['failed_U'].values())and agree:v['status']='CLOSED_NATIVE'
        else:v['status']='UNRESOLVED'
    hdr['native_identified']=all(v['status']=='CLOSED_NATIVE'for v in result.values())if complete and scored else None
    return hdr


def inspect(tag,score_id=None,manifest=None,*,slots=None):
    """Default is entirely label free. Missing slots may ONLY be used as numerical diagnostics."""
    assert tag in tuple(MODELS)
    if score_id is not None:
        assert slots is None and callable(score_id)
        manifest=stats._normalize(manifest)
    rates=stats.RATES if tag in 'BM'else ('1.25',)
    order=list(range(48))if slots is None else list(slots)
    assert order and len(set(order))==len(order)
    rows={k:[]for k in rates};missing=[];parents=set();seen=set();sources=set()
    for j in order:
        path=_path(tag,j)
        if not path.is_file():
            missing.append(j);continue
        raw=path.read_bytes();r=json.loads(raw)
        old=audit._path('Second',tag,j).read_bytes()
        assert hashlib.sha256(old).hexdigest()==r['previous_record']
        before=json.loads(old);idx=r['index']
        assert set(r['results'])==set(rates)and r['j']==j and idx not in seen and r['src']not in sources
        seen.add(idx);sources.add(r['src'])
        if score_id is not None:
            ref=manifest[idx]
            assert ref['sha']==r['src']and ref['ids']==r['qids']and ref['parent']not in parents
            parents.add(ref['parent'])
        for rate in rates:
            z=verify_record(r,before,tag,rate)
            z['record_sha']=hashlib.sha256(raw).hexdigest()
            if score_id is not None:
                z['parent']=ref['parent'];_scores(z,r,rate,score_id)
            rows[rate].append(z)
    complete=not missing and order==list(range(48))
    if score_id is not None and not complete:raise ValueError('Missing fixed single-row records')
    return dict(tag=tag,complete=complete,rows=rows,missing=missing,
                endpoints={k:_grade(v,complete)for k,v in rows.items()if v})


def _combined(audits):
    ret={}
    for rate in stats.RATES:
        tags=''.join(t for t in MODELS if t in audits and rate in audits[t]['rows'])
        if not tags:continue
        pack={k:audits[k]['rows'][rate]for k in tags}
        for slot in range(48):
            assert len({(z[slot]['sha'],z[slot]['index'],z[slot]['parent'])for z in pack.values()})==1
        eligibility={k:audits[k]['endpoints'][rate]['native_identified']for k in tags}
        result={}
        for batch,slots in [('DEV',range(48)),('DEV2',range(24)),('DEV1',range(24,48))]:
            block={}
            for name,group in stats._groups(tags):
                good=all(eligibility[k]for k in group)
                if name=='ALL'and not good:continue
                p=stats._aggregate(pack,group,slots)
                # _aggregate normally recognizes split/shift/nshift; residual has the same definition.
                for k in METHODS:
                    d=p['by_metric']['U'][k]
                    d['closer_means']=abs(d['D01']['mean']-d['D11']['mean'])-abs(d['D10']['mean']-d['D11']['mean'])
                p['identified']=good
                block[name]=p
            result[batch]=block
        ret[rate]=result
    return ret


def _gate(audits,panels):
    result={'BE':None,'ALL':None}
    if '1.25'not in panels:return result
    for group,tags in [('BE','BE'),('ALL','BENM')]:
        if not set(tags)<=audits.keys():continue
        closed=all(audits[k]['endpoints']['1.25']['native_identified']for k in tags)
        row=dict(native_identified=closed,primary_H=group=='BE')
        if group in panels['1.25']['DEV']:
            table=panels['1.25']['DEV'][group]['by_metric']['U']
            row['native_I']=table['native']['I']
            for m in METHODS:
                z=table[m]
                row[m]=dict(H=z['H'],C_alpha=z['C_alpha']['mean'],C_m=z['C_m']['mean'],
                        closer_means=z['closer_means'],closer_pages=z['closer']['mean'],
                        point_gate=z['H']['family_lo']>0 and z['C_alpha']['mean']>0 and z['closer_means']>0)
        row['H_supported']=closed and all(row[m]['point_gate']for m in METHODS)
        result[group]=row
    return result


def markdown(out):
    lines=['# A2 单条数值复测','',
        '保留原始 split、shift 和早先的 8 槽原生偏置结果。此表只用 Fix 同一布局、同一预算的无补齐单条运行，旧 Second 用于文件与端点回归，不把先前的分数拼入本次效应。','',
        '所有分支实际读取内容 j 对应的 K。残差分支在原生输出 Yj 上加 (αi−αj)(mj−t)，故保留原生 Yj 减显式重建的浮点残差。偏置分支在同一个当前查询下计算两端图像 LSE 的差，经 BF16 逐头掩码调用 ORIG。两式在实数中相同，有限精度误差和逐步贪心分叉另查。端点通过不能单独证明混合格充分。','',
        '|模型|净位|布局|页|无钩页|局部超限|假干预失败|旧单条分叉|残差分叉|偏置分叉|最大偏置舍入|两式容差比|状态|',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for tag,v in out['endpoints'].items():
        for rate,p in v.items():
            for l,m in p['layouts'].items():
                counts=[len(m['failures'][k])for k in ('local','sham','old')]+[len(m['sequence_fail'][k])for k in METHODS]
                z=m['maximum']
                lines.append('|'+ '|'.join(map(str,[tag,rate,l,m['n'],len(m['nohook_checked']),*counts,
                      f"{z['bias_round']:.6g}",f"{z['ratio']:.6g}",m['status']]))+'|')
    if 'stats'not in out:return '\n'.join(lines+['','仅检查生成序列和数值，未计算任务分。',''])
    gate=out['gate']['BE']
    if gate:
        lines+=['','预定 B/E 主组的原生端点'+('闭合'if gate['native_identified']else'未识别')+'。两条实现的 H 机制门槛'+
                 ('达到'if gate['H_supported']else'未达到')+'。本次为排错后的旧页复测，不能作为独立确认。']
    lines+=['','## 同一路径内的效应','',
        '每份父文档先在同一模型、同一实现内计算四格，再按组内固定模型等权平均。50,000 次配对重抽，种子 6122811。区间为四项调整的两侧百分位区间。未闭合时保留分模型和预定 B/E 的描述值，四模型不合并机制。','',
        '|净位|批次|模型|路径|闭合|原生 I|重建 I|H 与区间|总量|内容|非加性|页均接近差|总体接近差|',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for rate,sets in out['stats'].items():
        for batch,groups in sets.items():
            for name,p in groups.items():
                for m in METHODS:
                    b=p['by_metric']['U'];z=b[m]
                    columns=[stats._v(z[k]['mean'])for k in ('C_alpha','C_m','nonadd','closer')]
                    lines.append('|'+ '|'.join([rate,batch,name,m,'是'if p['identified']else'否',
                      stats._v(b['native']['I']['mean']),stats._v(z['I']['mean']),stats._ci(z['H']),
                      *columns,stats._v(z['closer_means'])])+'|')
    return '\n'.join(lines)+'\n'


def collect(score_id,manifest,tags=MODELS,out=None):
    """Run only at the scoring stage. Writes to a new directory inside R10 if requested."""
    if not callable(score_id)or not tags or len(set(tags))!=len(tags)or not set(tags)<=set(MODELS):raise ValueError('scorer/tags')
    if out is not None:folder=stats._dest(out)
    audits={t:inspect(t,score_id,manifest)for t in tags}
    result=dict(stage='Fix',S=1,formula='Yj+(alpha_i-alpha_j)*(m_j-t)',tags=tags,
                reference='Second: identity check only',seed=6122811,nboot=50000,family=4,
                note='KL contrasts on negative KL. No cross-path efficacy contrast.',
                endpoints={k:v['endpoints']for k,v in audits.items()})
    result['stats']=_combined(audits)
    result['gate']=_gate(audits,result['stats'])
    if out is not None:
        payload=json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1)
        logs=json.dumps({k:v['rows']for k,v in audits.items()},ensure_ascii=False,allow_nan=False,separators=(',',':'))
        text=markdown(result)
        folder.mkdir(parents=True,exist_ok=False)
        for fname,body in [('stats.json',payload),('rows.json',logs),('summary.zh.md',text)]:
            with (folder/fname).open('x',encoding='utf-8')as f:f.write(body)
        with (folder/'effects.csv').open('x',encoding='utf-8-sig',newline='')as f:
            w=csv.writer(f)
            w.writerow(['rate','panel','group','identified','metric','implementation','contrast','mean','CI_lo','CI_hi',
                'family_lo','family_hi','n','wins','losses','ties','drop_page_min','drop_page_max','drop_model'])
            for rate,blocks in result['stats'].items():
                for batch,groups in blocks.items():
                    for name,p in groups.items():
                        for metric,table in p['by_metric'].items():
                            for impl,row in table.items():
                                for label,z in row.items():
                                    if not isinstance(z,dict):z=dict(mean=z)
                                    w.writerow([rate,batch,name,p['identified'],metric,impl,label,
                                       *[z.get(k)for k in ('mean','lo','hi','family_lo','family_hi','n','wins',
                                                          'losses','ties','drop_page_min','drop_page_max')],
                                       json.dumps(z.get('drop_model',{}))])
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tags',nargs='+',choices=list(MODELS))
    cli.add_argument('--slots',type=int,nargs='+')
    args=cli.parse_args()
    data={t:inspect(t,slots=args.slots)['endpoints']for t in args.tags}
    print(markdown({'endpoints':data}))

