"""R11 unpadded uniform K/V audits. Takes explicit caller-supplied rows, no dataset reads."""
from pathlib import Path
from collections import Counter
from statistics import mean
import math,hashlib,json,csv,itertools
import numpy as np
if not __debug__:raise RuntimeError("Assertions required")
RATES=('12','21');CELLS=('00','10','01','11');METHODS=('residual','nshift')
NAMES=('native0','native1','sham0','sham1')+tuple(k+t for k in METHODS for t in CELLS)
QNAMES=NAMES+('ordinary0','ordinary1')+tuple('rawshift'+t for t in CELLS)
FAMILIES={'B':(35,5,14,1,45,54),'E':(42,6,23,2,70,84),'N':(30,5,19,2,50,60),'M':(35,5,19,2,50,60),'Q':(28,1,27,4,70,84)}
METRICS=('U','first','second','both','KL')
BASE=Path(__file__).resolve().parent

def _hash(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def _rule(tag):
    L,period,last,hh,_,capacity=FAMILIES[tag]
    groups=list(range(period-1,last+1,period))
    owner=[i if i<=last else last if (i+1)%period==0 else last-1 for i in range(L)]
    dim=[128 if tag=='Q' else 512 if tag in 'BE'and i in groups else 256 for i in range(last+1)]
    assert capacity==3*sum(dim)//min(dim)
    return dict(n=L,S=last+1,h=hh,cap=capacity,sources=groups,full=list(range(period-1,L,period)),owner=owner,widths=dim)
def _match(a,b):
    return all(a[t]==b[t]for t in ('first','own','history'))and all(a['sequence'][t]['ids']==b['sequence'][t]['ids']for t in ('first','own','fixed'))
def _diff(a,b):
    out={}
    for t in ('first','fixed','own'):
        x,y=a['sequence'][t],b['sequence'][t];u,v=x['ids'],y['ids']
        lock=t!='own'or a['history']==b['history']
        fork=next((i for i,(l,r)in enumerate(zip(u,v))if l!=r),None)
        if fork is not None:
            out[t]=dict(step=fork+1,left=u[fork],right=v[fork],gap_left=x['margins'][fork],gap_right=y['margins'][fork],own_context_identical=lock)
        elif len(u)!=len(v):
            out[t]=dict(step=min(len(u),len(v))+1,length_only=True,own_context_identical=lock)
    return out
def _check_seq(t):
    assert len(t['kl'])==2 and all(u>=-1.e-8 and math.isfinite(u)for u in t['kl'])
    assert len(t['history'])==64
    for phase in ('first','fixed','own'):
        q=t['sequence'][phase];ids=q['ids']
        assert len(ids)==len(q['margins'])and 1<=len(ids)<=24 and q['length']==q['width']>0
        assert all(math.isfinite(g)and g>=0 for g in q['margins'])
        if phase=='fixed':
            assert len(ids)==1
        else:
            u=t[phase];n=len(u['ids'])
            assert ids[:n]==u['ids']and len(ids)==n+int(u['eos'])
            assert isinstance(u['text'],str)and (u['eos']or len(ids)==24)
def _pair(z,name,one,two):
    answers=z['answers'];a=answers[one];b=answers[two]
    pair=z['compare'][name];diffs=_diff(a,b)
    assert set(pair)=={'first','fixed','own'}
    peaks=[]
    for phase,val in pair.items():
        assert val['same_sequence']==(a['sequence'][phase]['ids']==b['sequence'][phase]['ids'])
        assert val['common_history']==(phase!='own'or a['history']==b['history'])
        assert val['same_width']==(a['sequence'][phase]['width']==b['sequence'][phase]['width'])
        if phase in diffs and 'left'in diffs[phase]:
            assert val['fork']==diffs[phase]['step']-1
        if val['common_history']:
            x=val['logit_differences'];assert all(np.isfinite(x))and min(x)>=0
            assert val['first_logit_max']==x[0]and val['common_max']==max(x);peaks+=x
    return dict(same=_match(a,b),forks=diffs,common_steps=len(peaks),max_logit=max(peaks),
             kl_gap=max(abs(x-y)for x,y in zip(a['kl'],b['kl'])))
def _cert(info,rule,rate,physical,expected_bit):
    for gain in ('ls','ip'):
        f=info[gain]
        assert f['mode'].lower()==gain
        assert isinstance(f['sha'],str)and len(f['sha'])==64 and int(f['sha'],16)>=0
        assert f['layout']==[expected_bit for _ in range(rule['S'])]and f['cap']==rule['cap']
        N=physical['N'];s=physical['s'];hh=rule['h'];by=[]
        for w in rule['widths']:
            by.append(hh*(4*w*s+4*w+4*N+N*w*sum(expected_bit)//8))
        header=4*(8+rule['n']+5*rule['S'])
        assert f['by_source']==by and f['header']==header and f['bytes']==header+sum(by)
    assert info['ls']['bytes']==info['ip']['bytes']
    return dict(layout_hash=_hash(info['ls']['layout']),ls=info['ls']['sha'],ip=info['ip']['sha'],bytes=info['ls']['bytes'])

def _positions(m,files,rule):
    # Recover s and N from actual receipts if caller did not repeat them outside.
    A=m['physical'];h=rule['h'];dim=rule['widths'][0]
    charge=files['12']['ls']['by_source'][0]
    N=round((charge/h-4*dim*(A+1))/(4.+dim*3./8.-4*dim))
    assert 0<N<A
    return dict(N=N,s=A-N)
def _audit_layout(tag,z,rule,audit):
    ds=z['diagnostics'];ans=z['answers'];names=QNAMES if tag=='Q'else NAMES
    assert set(ans)==set(z['names'])==set(names)==set(ds['roles'])
    assert z['sources']==rule['sources']and z['readers']==rule['full']
    refs={int(k):u for k,u in ds['reads'].items()}
    assert sorted(refs)==z['readers']
    for reader,r in refs.items():
        source=rule['owner'][reader]
        assert r['owner']==source and r['kv_heads']==rule['h']and r['dim']==rule['widths'][source]
        assert r['heads']%rule['h']==0 and r['gqa']==[i*rule['h']//r['heads']for i in range(r['heads'])]
        assert not r.get('softcap')and math.isfinite(r['scale'])and r['scale']>0
        if tag=='Q':assert math.isclose(r['scale'],128**-.5)and r['heads']==28 and not r.get('sliding_window')
    for name,u in ans.items():
        _check_seq(u)
        a=ds['roles'][name]
        if tag=='Q'and name.startswith(('native','ordinary')):continue
        assert len(a['heads'])==len(refs)*2
        assert all(math.isfinite(w)for w in a['maxima'].values())
        assert a['calls']==sum(len(x['ids'])for x in u['sequence'].values())*len(refs)
        if audit:assert len(a['fp64'])==2*len(refs)
    comparisons={k:_pair(z,k,*k.split('__'))for k in z['compare']}
    def matched(a,b):return comparisons[a+'__'+b]['same']
    flags={q:all(matched('native'+j,q+j+j)for j in '01')for q in METHODS}
    sham=all(matched('native'+j,'sham'+j)and comparisons['native'+j+'__sham'+j]['max_logit']==0 for j in '01')
    maxima=ds['maxima']
    fields=('alpha_step','bias_abs','residual_increment','residual_write','shift_write')if tag=='Q'else ('delta_alpha','residual_step','residual_cast','nshift_step','bias')
    control=[]
    for name in ('sham0','sham1','residual00','residual11','nshift00','nshift11'):
        v=ds['roles'][name]['maxima']
        if any(v[k]!=0 for k in fields):control.append(name)
    numeric=not control and bool(ds['local_ok'])and not ds['self_control_fail']and maxima['ratio']<=1 and maxima['identity_ratio']<=1
    if audit and tag!='Q':
        assert 'projection_trace'in ds
        off=z['nohook'];assert set(off)=={'native0','native1'}
        nohook=all(t['first']and t['fixed']and t['own']and t['same_width']and t['kl_max']<=1.e-10 for t in off.values())
    else:nohook=True
    fp=[np.array(v,dtype=float)for row in ds['roles'].values()for _,v in row.get('fp64',[])]
    fpmax=np.stack(fp).max((0,1)).tolist()if fp else None
    return dict(local=numeric,sham=sham,nohook=nohook,audit=audit,same=flags,mixed={k:matched('residual'+k,'nshift'+k)for k in CELLS},
        failures=control,maxima=maxima,fp64_max=fpmax,pairs=comparisons)

def verify(row,allow=None):
    m=row['mech'];tag=row['tag'];j=row['j']
    assert tag in FAMILIES and m['model']==tag and type(j)is int and 0<=j<48
    if allow is not None:
        if isinstance(allow,dict):allow=allow['dev']
        v=allow[j]
        assert len(allow)==48 and v['src']==row['src']and v['qids']==row['qids'] and j==v['j']
    assert m['scope']=='all' and m['S']==1 and not m['probe']and m['mask_dtype']=='bf16'
    assert set(m['layouts'])==set(row['files'])==set(RATES)
    assert len(m['common'])==2 and all(len(c)==64 for c in m['common'])
    assert m['logical']==m['physical']+m['rope_delta']and m['rope_delta']<=0
    if tag!='Q':assert m['rope_delta']==0
    rule=_rule(tag)
    sizes=_positions(m,row['files'],rule)
    for k,val in sizes.items():
        if k in row:assert row[k]==val
    results={}
    for layout in RATES:
        rate=[int(k)for k in layout]
        paid=_cert(row['files'][layout],rule,layout,sizes,rate)
        results[layout]=dict(**_audit_layout(tag,m['layouts'][layout],rule,m['audit']),**paid)
    assert results['12']['bytes']==results['21']['bytes']
    return dict(tag=tag,j=j,src=row['src'],qids=row['qids'],layouts=results,**sizes,
                rope_delta=m['rope_delta'],common=m['common'],physical=m['physical'],logical=m['logical'])

def _score(u,qids,score_id):
    s1,s2=[100*score_id(i,u[k]['text'])for i,k in zip(qids,('first','own'))]
    assert 0<=s1<=100 and 0<=s2<=100
    return dict(U=min(s1,s2),first=s1,second=s2,both=100*int(s1==s2==100),kl=mean(u['kl']),
        KL=mean(u['kl']),KL_first=u['kl'][0],KL_fixed=u['kl'][1],
        blank_first=int(not u['first']['text'].strip()),blank_second=int(not u['own']['text'].strip()),
        truncated_first=int(not u['first']['eos']),truncated_second=int(not u['own']['eos']))
def _effect(by,measure):
    def gain(label):
        v=by['21'][label][measure]-by['12'][label][measure]
        return -v if measure=='KL'else v
    a=gain('native0');b=gain('native1')
    result=dict(native=dict(D00=a,D11=b,I=a-b))
    for method in METHODS+(('rawshift',)if 'rawshift00'in by['12']else ()):
        x,y,z,t=[gain(method+k)for k in CELLS]
        ca=(x-y+z-t)/2;cm=(x-z+y-t)/2
        assert abs(ca+cm-x+t)<1.e-8 and abs(ca-cm-(z-y))<1.e-8
        result[method]=dict(D00=x,D10=y,D01=z,D11=t,I=x-t,H=z-y,C_alpha=ca,C_m=cm,nonadd=t-y-z+x,
         closer=abs(z-t)-abs(y-t),I_minus_native=x-t-(a-b))
    return result

def _grade(tag,layout,rows,complete):
    panels=[v['layouts'][layout] for v in rows]
    indices=[v['j'] for v in rows]
    def bad(isok):return [j for j,p in zip(indices,panels)if not isok(p)]
    local=bad(lambda t:t['local']);sham=bad(lambda t:t['sham']);nohook=bad(lambda t:t['nohook'])
    endpoint={q:bad(lambda t:t['same'][q])for q in METHODS}
    mixed={i:bad(lambda t:t['mixed'][i])for i in CELLS}
    audit=[j for j,p in zip(indices,panels)if p['audit']]
    score_failed=bad(lambda t:t.get('matches_score',True))
    enough=complete and bool(audit)
    if enough and not (local or sham or nohook or score_failed or any(endpoint.values())):
        status='CLOSED_NATIVE'
    else:status='UNRESOLVED'if complete else 'INCOMPLETE'
    maxima={k:max(v['maxima'][k] for v in panels) for k in panels[0]['maxima']}
    fp=[v['fp64_max']for v in panels if v['fp64_max']]
    return dict(tag=tag,layout=layout,n=len(rows),status=status,audits=audit,local=local,sham=sham,nohook=nohook,
       endpoint=endpoint,score_mismatch=score_failed,mixed=mixed,maxima=maxima,
       fp64_max=np.max(np.asarray(fp),0).tolist()if fp else None)

def aggregate(rows,score_id=None,allow=None,out=None):
    """Rows from *one* model. A callable score_id(qid, text) is supplied only after full opening."""
    data=sorted(rows,key=lambda r:r['j']);assert data
    tags={r['tag']for r in data};assert len(tags)==1
    tag=next(iter(tags));checked=[];ids=set()
    for record in data:
        row=verify(record,allow)
        assert row['j']not in ids
        ids.add(row['j']);checked.append(row)
    assert len({r['src']for r in checked})==len(checked)
    if allow is not None:
        docs=allow['dev']if isinstance(allow,dict)else allow
        assert len({docs[r['j']]['parent']for r in checked})==len(checked)
    complete=ids==set(range(48))and allow is not None
    arms=[];forks=[];fx=[]
    for record,row in zip(data,checked):
        j=row['j']
        if score_id is not None:row['effects']={}
        by={}
        for layout in RATES:
            ans=record['mech']['layouts'][layout]['answers'];ds=row['layouts'][layout]
            for k,v in ds['pairs'].items():
                for turn,detail in v['forks'].items():forks.append(dict(tag=tag,j=j,layout=layout,pair=k,turn=turn,**detail))
            if score_id is None:continue
            by[layout]={key:_score(u,row['qids'],score_id) for key,u in ans.items()}
            for n,res in by[layout].items():
                arms.append(dict(tag=tag,j=j,layout=layout,name=n,bytes=ds['bytes'],**res))
            ds['matches_score']=all(by[layout]['native'+i]['U']==by[layout][key]['U']
               for i in '01'for key in ('sham'+i,'residual'+i*2,'nshift'+i*2))
        if score_id is not None:
            row['scores']=by
            row['effects']={k:_effect(by,k)for k in METRICS}
            for k,cells in row['effects'].items():
                for method,v in cells.items():
                    fx.append(dict(tag=tag,j=j,metric=k,method=method,**v))
    summary={layout:_grade(tag,layout,checked,complete)for layout in RATES}
    result=dict(tag=tag,n=len(data),complete=complete,scored=score_id is not None,
                status={layout:h['status']for layout,h in summary.items()},diagnostics=summary,
                closed=all(v['status']=='CLOSED_NATIVE'for v in summary.values()),arms=arms,pages=checked,forks=forks)
    if out is not None:
        parent=Path(out).absolute()
        assert parent.resolve()==parent and parent.is_relative_to(BASE) and '..'not in parent.parts
        parent.mkdir(exist_ok=False,parents=True)
        for label,items in [('arms',arms),('forks',forks),('effects',fx)]:
            if not items:continue
            with (parent/(label+'.csv')).open('x',encoding='utf-8-sig',newline='')as f:
                w=csv.DictWriter(f,list(dict.fromkeys(k for a in items for k in a)))
                w.writeheader();w.writerows(items)
        sample={k:v for k,v in result.items()if k not in ('arms','pages','forks')}
        with (parent/'status.json').open('x',encoding='utf8')as f:json.dump(sample,f,ensure_ascii=False,allow_nan=False,indent=1)
        with (parent/'rows.json').open('x',encoding='utf8')as f:json.dump(checked,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return result
