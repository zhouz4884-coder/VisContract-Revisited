"""Workstation-only A1/A2 endpoint and effect calculations. Caller supplies the authorized pages.
No path lookup, label loading, protocol decisions or automatic sample filtering.
"""
import math
from statistics import mean
from itertools import zip_longest

CELLS=('00','10','01','11')
LAYERS=('solo','native','direct','split','shift')


def _quality(y,qids,score_id):
    first=100.*float(score_id(qids[0],y['first']['text']))
    own=100.*float(score_id(qids[1],y['own']['text']))
    assert 0<=first<=100 and 0<=own<=100
    return dict(first=first,own=own,both=100.*int(first==100 and own==100),U=min(first,own),
                first_cut=not y['first']['eos'],own_cut=not y['own']['eos'],KL=mean(y['kl']),
                KL_first=y['kl'][0],KL_fixed=y['kl'][1])


def _first_delta(a,b):
    return next((j for j,(x,y) in enumerate(zip_longest(a,b))if x!=y),None)


def _pair(answers,vals,a,b):
    x,y=answers[a],answers[b]
    record=dict(U=vals[b]['U']-vals[a]['U'],same_history=x['history']==y['history'])
    for turn in ('first','own','fixed'):
        u=x['sequence'][turn];v=y['sequence'][turn]
        i=_first_delta(u['ids'],v['ids'])
        record['same_'+turn]=(i is None and (turn=='fixed'or x[turn]==y[turn]))
        if i is not None:
            def value(z,k):return z[k][i]if i<len(z[k])else None
            record[turn]=dict(position=i,tokens=[value(r,'ids')for r in (u,v)],
                          margins=[value(r,'margins')for r in (u,v)],
                          same_prompt=turn!='own'or record['same_history'])
    record['ok']=all(record[k]for k in ('same_first','same_own','same_history','same_fixed'))and record['U']==0.
    return record


def compare(trace):
    """Earliest observed layer differences for first prediction and first greedy fork on same prompt."""
    out={}
    for (phase,step,layer,part),diff in trace['trace']:
        for (a,b),d in zip(trace['layer_pairs'],diff):
            if d<=0:continue
            label=f'{phase}/{step}/{a}__{b}'
            rec=out.setdefault(label,dict(first_layer=layer,first_part=part,first_max=d))
            rec.setdefault(part,dict(layer=layer,maximum=d))
    return out


def _effect(x):
    x00,x10,x01,x11=(x[k]for k in CELLS)
    alpha=(x00-x10+x01-x11)/2
    shape=(x00-x01+x10-x11)/2
    I=x00-x11;H=x01-x10
    assert math.isclose(alpha+shape,I,abs_tol=1e-9)and math.isclose(alpha-shape,H,abs_tol=1e-9)
    return dict(I=I,H=H,C_alpha=alpha,C_m=shape,nonadd=x11-x10-x01+x00,
                closer=abs(x01-x11)-abs(x10-x11))


def page(a,qids,score_id,nshift=None):
    """a=aa10.run_page return value. score_id(qid,text) in [0,1]. Keep strata separate."""
    if not __debug__:raise RuntimeError("Assertions required")
    assert not a['probe'] and len(qids)==2 and a['version']==1
    result=dict(scope=a['scope'],common=a['common'],layouts={},effects={})
    if nshift is not None:
        assert nshift['common']==a['common']and nshift['scope']==a['scope']and not nshift['probe']
        assert set(nshift['layouts'])==set(a['layouts'])
        result['nshift_dtype']=nshift['mask_dtype']
    for label,z in a['layouts'].items():
        ans=z['answers'];ds=z['diagnostics']
        vals={k:_quality(v,qids,score_id)for k,v in ans.items()}
        if 'nohook'in z:
            sham=all(v['first'] and v['first_ids'] and v['kl_gap']<1.e-8 and
                      (v['own']or not v['own_same_width'])for v in z['nohook'].values())
        else:sham=None
        pairs={};native=matched=True
        for cell,b in [('00','0'),('11','1')]:
            for alg in ('split','shift'):
                for route in ('solo','native','direct'):
                    key=route+b+'__'+alg+cell
                    pair=_pair(ans,vals,route+b,alg+cell)
                    pairs[key]=pair
                    if route=='direct':matched &=pair['ok']
                    else:native &=pair['ok']
            pairs['solo'+b+'__native'+b]=_pair(ans,vals,'solo'+b,'native'+b)
        result['layouts'][label]=dict(scores=vals,comparisons=pairs,local=ds['local_ok'],native=native,
                                   matched=matched,sham=sham,first_layer=compare(ds))
        if nshift is not None:
            data=nshift['layouts'][label]
            assert data['sources']==z['sources'] and data['readers']==z['readers']
            names={k:'nbase'+k[-1]if k.startswith('native')else k for k in data['answers']}
            ans2=dict(ans)
            assert not set(names.values()).intersection(ans2)
            for k,y in data['answers'].items():
                name=names[k];ans2[name]=y
                vals[name]=_quality(y,qids,score_id)
            cn=data['diagnostics'];combined={};same=solo=sham=True
            for cell,b in [('00','0'),('11','1')]:
                for route in ('nbase','solo','native','sham'):
                    pair=_pair(ans2,vals,route+b,'nshift'+cell)
                    combined[route+b+'__nshift'+cell]=pair
                    if route=='nbase':same &=pair['ok']
                    if route=='solo':solo &=pair['ok']
                pair=_pair(ans2,vals,'nbase'+b,'sham'+b)
                combined['nbase'+b+'__sham'+b]=pair
                sham &=pair['ok']
            result['layouts'][label]['nshift']=dict(comparisons=combined,local=cn['local_ok'],
                zero_exact=cn['native_zero_exact'],batch=same,solo=solo,sham=sham,
                first_layer=compare(cn),maxima=cn['maxima'])
    if 'legacy'in a:
        z=a['legacy'];ans=z['answers']
        vals={k:_quality(v,qids,score_id)for k,v in ans.items()}
        pairs={u+'__'+v:_pair(ans,vals,u,v)for u,v in
               [('end','joint'),('end','cc11'),('old','cc00'),('old','no_op')]}
        result['legacy']=dict(scores=vals,comparisons=pairs,first_layer=compare(z['diagnostics']))
    if set(result['layouts'])=={'J','F'}:
        J,F=[result['layouts'][k]['scores']for k in ('J','F')]
        for metric in ('U','first','own','both','KL'):
            # KL reported separately in the larger-is-better -KL convention.
            def D(key):
                return (F[key][metric]-J[key][metric])*(-1 if metric=='KL'else 1)
            row={}
            for t in (('solo','native','direct','nbase')if nshift is not None else ('solo','native','direct')):
                x,y=D(t+'0'),D(t+'1')
                row[t]=dict(D00=x,D11=y,I=x-y)
            for t in (('split','shift','nshift')if nshift is not None else ('split','shift')):
                d={k:D(t+k)for k in CELLS}
                z=_effect(d)
                row[t]={**{'D'+k:v for k,v in d.items()},**z,
                        'I_minus_solo':z['I']-row['solo']['I'],'I_minus_batch':z['I']-row['nbase'if t=='nshift'else 'native']['I']}
            result['effects'][metric]=row
    return result


def _group_effect(rows):
    out={}
    for metric in rows[0]['effects']:
        values=[r['effects'][metric]for r in rows]
        out[metric]={}
        for layer,fields in values[0].items():
            u={k:mean(r[layer][k]for r in values)for k in fields}
            if 'D10'in u:
                u['closer_means']=abs(u['D01']-u['D11'])-abs(u['D10']-u['D11'])
            out[metric][layer]=u
    return out


def summary(rows):
    """One model, one action scope, one budget. Caller must verify ids/expected n and archive identities.
    A private J-only regression is sequence evidence only. It cannot grade the two-layout H.
    """
    rows=list(rows)
    assert rows  # Identical prompts can occur on different source documents.
    assert len({r['scope']for r in rows})==1
    assert all(set(r['layouts'])==set(rows[0]['layouts'])for r in rows)
    assert len(set(r.get('nshift_dtype')for r in rows))==1
    effects=_group_effect(rows)
    both=bool(effects)
    def sign(v):return int(v>1e-10)-int(v< -1e-10)
    same_H=sign(effects['U']['split']['H'])==sign(effects['U']['shift']['H'])if both else None
    answer=dict(count=len(rows),scope=rows[0]['scope'],effects=effects,direction_agrees=same_H,layouts={})
    for k in rows[0]['layouts']:
        z=[r['layouts'][k]for r in rows]
        native=all(a['native']for a in z)
        matched=all(a['matched']for a in z)
        local=all(a['local']for a in z)
        saw_sham=any(a['sham']is not None for a in z)
        sham=saw_sham and all(a['sham']is not False for a in z)
        status='UNRESOLVED'
        if local and sham:
            if matched:status='MATCHED_ONLY'
            if native and same_H is True:status='CLOSED_NATIVE'
        issues={}
        for name in z[0]['comparisons']:
            q=[a['comparisons'][name]for a in z]
            bad=[i for i,a in enumerate(q)if not a['ok']]
            worst=max(range(len(q)),key=lambda i:abs(q[i]['U']))
            issues[name]=dict(forks=bad,fraction=len(bad)/len(q),score_changed=sum(a['U']!=0 for a in q),
                              worst_at=worst if q[worst]['U']else None,worst_U_delta=q[worst]['U'])
        answer['layouts'][k]=dict(status=status,local=local,sham=sham,saw_sham=saw_sham,
                               native_sequences=native,matched_sequences=matched,details=issues)
        if 'nshift_dtype'in rows[0]:
            ns=[a['nshift']for a in z]
            agree=both and same_H and sign(effects['U']['split']['H'])==sign(effects['U']['nshift']['H'])
            ok={key:all(r[key]for r in ns)for key in ('local','batch','solo','sham','zero_exact')}
            ns_pairs={}
            for key in ns[0]['comparisons']:
                qq=[r['comparisons'][key]for r in ns]
                fails=[j for j,v in enumerate(qq)if not v['ok']]
                worst=max(range(len(qq)),key=lambda j:abs(qq[j]['U']))
                ns_pairs[key]=dict(forks=fails,fraction=len(fails)/len(qq),score_changed=sum(v['U']!=0 for v in qq),
                    worst_at=worst if qq[worst]['U']else None,worst_U_delta=qq[worst]['U'])
            passes=all(ok.values())and local and agree
            answer['layouts'][k]['nshift']=dict(**ok,details=ns_pairs,mask_dtype=rows[0]['nshift_dtype'],
                direction_agrees=bool(agree)if both else None,
                status='CLOSED_NATIVE'if passes else 'UNRESOLVED',
                strict_combined='CLOSED_NATIVE'if passes and status=='CLOSED_NATIVE' else 'UNRESOLVED')
    if any('legacy'in r for r in rows):
        assert all('legacy'in r for r in rows)
        a=[r['legacy']for r in rows]
        answer['legacy']={k:dict(forks=sum(not z['comparisons'][k]['ok']for z in a),
                      score_changed=sum(z['comparisons'][k]['U']!=0 for z in a),
                      mean_U_delta=mean(z['comparisons'][k]['U']for z in a))for k in a[0]['comparisons']}
    return answer

