"""CPU A1/A2 endpoint triage. No score callable or manifest is imported.
Default CLI reads only the explicitly named, bounded R10 records and does NOT score.
"""
from pathlib import Path
from collections import defaultdict
from itertools import zip_longest
import argparse,json,hashlib,math
import aa10_endpoint as ep
if not __debug__:raise RuntimeError("Assertions required")

HERE=Path(__file__).absolute().parent
STAGES={'Reg':24,'Old':24,'Mech':48,'Second':48}
TAGS=('B','E','N','M')


def _path(stage,tag,i):
    if stage not in STAGES or tag not in TAGS or type(i)is not int or i not in range(STAGES[stage]):
        raise ValueError('outside fixed R10 scope')
    f=HERE/'results'/(stage+tag)/(f'probe{i}.json'if stage=='Reg'else f'i{i:04d}.json')
    if f.resolve(strict=False)!=f or any(q.is_symlink()or getattr(q,'is_junction',lambda:False)()for q in (f,*f.parents)):
        raise ValueError('redirected audit path')
    return f


def _diff(a,b):
    result={}
    stages=('first','fixed','own')if 'own'in a['sequence']else ('first','fixed')
    for name in stages:
        x,y=[v['sequence'][name]for v in (a,b)]
        i=next((j for j,(p,q)in enumerate(zip_longest(x['ids'],y['ids']))if p!=q),None)
        if i is not None:
            result[name]=dict(at=i,common=name!='own'or a['history']==b['history'],
               tokens=[z['ids'][i]if i<len(z['ids'])else None for z in (x,y)],
               top2_margin=[z['margins'][i]if i<len(z['margins'])else None for z in (x,y)])
        if name!='fixed'and a[name]!=b[name] and i is None:
            result[name]={'decoded_difference':True}
    return result


def _route(z):
    d=z['diagnostics'];pairs=z['compare']
    maxdelta={}
    for phase,q in pairs.items():
        for key,entry in q.items():
            if entry['common_max']is not None:
                maxdelta[key]=max(maxdelta.get(key,0.),entry['common_max'])
    head={}
    for _,values in d['heads']:
        for slot in values:
            for point in slot:
                for k,val in zip(d['head_columns'],point):
                    head[k]=max(head.get(k,0.),abs(val))
    return dict(shapes={u:v['sequence']['first']['width']for u,v in z['answers'].items()if u in ('native0','old')},
              local=d['local_ok'],maxima=d['maxima'],worst_at=d['worst_at'],head_absmax=head,
              nohook=z.get('nohook'),zero_exact=d.get('native_zero_exact'),layers=ep.compare(d),
              logit_max=maxdelta,reads=d['reads'],same_input=d.get('same_input_max_by_slot'))


def numeric(a,nshift=None,old_reference=None):
    """Only role checks, token ids, numerical agreement and divergence locations. No gold lookup."""
    out={'scope':a['scope'],'probe':a['probe'],'arms':{},'pairs':{}}
    if nshift is not None:
        assert a['scope']==nshift['scope']and a['common']==nshift['common']
        assert set(a['layouts'])==set(nshift['layouts'])and a['probe']==nshift['probe']
        out['mask_dtype']=nshift['mask_dtype']
    def check(label,x,y):
        out['pairs'][label]=_diff(x,y)
    for layout,z in a['layouts'].items():
        out['arms'][layout]=_route(z)
        ans=z['answers']
        for endpoint in ('0','1'):
            for mode in ('split','shift'):
                for cmp in ('solo','native','direct'):
                    u=cmp+endpoint;v=mode+endpoint*2
                    check(layout+'/'+u+'__'+v,ans[u],ans[v])
            check(layout+'/solo'+endpoint+'__native'+endpoint,ans['solo'+endpoint],ans['native'+endpoint])
        if nshift:
            w=nshift['layouts'][layout]
            assert w['sources']==z['sources'] and w['readers']==z['readers']
            out['arms'][layout+'/nshift']=_route(w)
            b=w['answers']
            for end in ('0','1'):
                for u,v in [('native'+end,'nshift'+end*2),('native'+end,'sham'+end),('sham'+end,'nshift'+end*2)]:
                    check(layout+'/8/'+u+'__'+v,b[u],b[v])
                check(layout+'/solo'+end+'__nshift'+end*2,ans['solo'+end],b['nshift'+end*2])
                check(layout+'/native12_'+end+'__native8_'+end,ans['native'+end],b['native'+end])
    if 'legacy'in a:
        z=a['legacy'];ans=z['answers']
        out['arms']['legacy']=_route(z)
        for u,v in [('old','old_copy'),('old','no_op'),('full','full_copy'),('end','joint'),
                    ('end','cc11'),('old','cc00'),('joint','cc11')]:
            check('legacy/'+u+'__'+v,ans[u],ans[v])
        if old_reference is not None:
            assert not a['probe'] and old_reference['common']==a['common']
            out['legacy_reference']={k:{phase:old_reference['answers'][k][phase]==row[phase]
                                       for phase in ('first','own')}for k,row in ans.items()}
    return out


def _physical(tag,scope,z):
    """Independent expected global physical maps for the four fixed checkpoints."""
    length,period,last,heads,dim={'B':(35,5,14,1,512),'E':(42,6,23,2,512),
        'M':(35,5,19,2,256),'N':(30,5,19,2,256)}[tag]
    owners=list(range(period-1,last+1,period))
    if scope=='private':owners=owners[:-1]
    expected={i:min(i,last)for i in range(period-1,length,period)if min(i,last)in owners}
    assert owners==z['sources'] and list(expected)==z['readers'],(tag,scope)
    reads={int(k):v for k,v in z['diagnostics']['reads'].items()}
    assert set(reads)==set(expected)
    for k,r in reads.items():
        assert r['owner']==expected[k]and r['H']==8 and r['kv_heads']==heads and r['dim']==dim
        assert r['gqa']==[i*heads//8 for i in range(8)]and r['scale']==1. and not r['softcap']
    assert set(z.get('changed',[]))<=set(owners)
    return dict(owners=owners,readers=list(expected),mapping=expected,qheads=8,kvheads=heads,
                dim=dim,scale=1.,softcap=None,changed=z.get('changed'))


def _claims(row,stage,tag,path,a,b):
    controls={};signals={}
    for name,item in a['layouts'].items():
        controls[name]=_physical(tag,a['scope'],item)
        if b is not None:
            _physical(tag,b['scope'],b['layouts'][name])
    if stage in ('Mech','Second'):
        assert a['scope']=='all'and set(a['layouts'])=={'J','F'}and b is not None
        assert a['common']==row['hist']and a['common']==b['common']
        budget=path.split('/')[1]
        item=row['results'][budget];files=item['files']
        costs={z['bytes']for k,z in files.items()if k.startswith(('J_','F_'))}
        assert len(costs)==1
        for k in ('J_LS','J_IP','F_LS','F_IP'):
            assert k in files and len(files[k]['sha'])==64
            p=item['names'][k]
            assert files[k]['sha']==files[p]['sha']
        # Distinguish true 17-slot deployment and single-row answers from diagnostic results.
        for k in ('J','F'):
            for t,rule in enumerate(('LS','IP')):
                y=item['answers'][k+'_'+rule]
                sol=a['layouts'][k]['answers'][f'solo{t}']
                signals[k+'_'+rule]=[y[phase]==sol[phase]for phase in ('first','own')]
        return dict(physical=controls,bytes=costs.pop(),batch17_vs_solo=signals,rate=budget)
    assert a['scope']=='private' and set(a['layouts'])=={'J'}and 'legacy'in a
    read=a['legacy']['diagnostics']['reads']
    assert {int(k):v['owner']for k,v in read.items()}==controls['J']['mapping']
    info=dict(physical=controls,rate='1.25')
    if stage=='Old':
        flags=row['reg']
        assert set(flags)==set(a['legacy']['answers'])
        assert all(len(v)==2 and all(type(t)is bool for t in v) for v in flags.values())
        info['old_comparisons']=len(flags)
        info['old_mismatch']=[key for key,values in flags.items()if not all(values)]
        cap=dict(B=45,E=70,M=50,N=50)[tag]
        files=row['files']
        names=[f'{cap}-old_{s}'for s in ('ls','all')]
        assert len(set(files[k]['bytes']for k in names))==1
        assert all(len(files[k]['sha'])==64 for k in names)
        info['bytes']=files[names[0]]['bytes']
    return info


def _records(row,tag,stage):
    if stage not in ('Mech','Second'):
        yield from _main_records(row)
        return
    assert set(row['results'])=={'1.25','1.5'}
    for budget in ('1.25','1.5'):
        result=row['results'][budget]
        if budget=='1.5'and tag in ('N','E'):
            assert 'a' not in result and 'nshift'not in result
            assert set(result['single'])=={'J_LS','J_IP','F_LS','F_IP'}
            continue
        yield 'results/'+budget+'/a',result['a'],result['nshift']


def _saved_scores(z,reference,qids,score_id):
    rows={}
    for arm,v in reference['answers'].items():
        if arm not in z['legacy']['scores']:continue
        u=min(100*score_id(q,v[k]['text'])for q,k in zip(qids,('first','own')))
        rows[arm]=dict(previous=u,delta=z['legacy']['scores'][arm]['U']-u)
    return rows


def _main_records(row):
    """Resolve named in-memory aa10 return values. Never interpret fields as filenames."""
    def is_run(x):
        return isinstance(x,dict)and {'common','scope','layouts','probe'}<=x.keys()
    def scan(x,path):
        if is_run(x):yield path,x
        elif isinstance(x,dict)and len(path)<4:
            for key,v in x.items():
                if isinstance(v,dict):yield from scan(v,path+(str(key),))
    raw=list(scan(row,()))
    if not raw:raise ValueError("missing a field")
    orig=[(k,x)for k,x in raw if 'mask_dtype'not in x]
    if not orig:raise ValueError("nshift-only entry; join verified page in memory before audit")
    for path,a in orig:
        partners=[(k,b)for k,b in raw if 'mask_dtype'in b and b['common']==a['common']
                 and b['scope']==a['scope']and b['probe']==a['probe']and set(b['layouts'])==set(a['layouts'])]
        if len(orig)>1 or len(partners)>1:
            partners=[(k,b)for k,b in partners if k[:-1]==path[:-1]or
                     (len(k)==len(path)and k[1:]==path[1:]and len(k)>1)]
        if len(partners)>1:raise ValueError("ambiguous nshift, use numeric(a,b) on each separate pair")
        if len(orig)>1 and not partners and any('mask_dtype'in b for k,b in raw):
            raise ValueError("match layout and rate explicitly")
        yield '/'.join(path)or 'a',a,(partners[0][1]if partners else None)


def _item(manifest,i):
    if manifest is None:return None
    if not isinstance(manifest,dict):raise ValueError('expected mapping by old document index')
    return manifest[i]if i in manifest else manifest[str(i)]


def aggregate(pages):
    """Page order fixed by input. Does not discard failed controls or short sequences."""
    agg=defaultdict(list);summary={};layout=defaultdict(list)
    for item in pages:
        r=item['numeric'];idx=item['index']
        for k,z in r['pairs'].items():agg[k].append((idx,z))
        for k,z in r['arms'].items():layout[k].append((idx,z))
    for k,points in agg.items():
        summary[k]={'n':len(points),'forks':[i for i,v in points if v]}
        for phase in ('first','fixed','own'):
            summary[k][phase]=[i for i,v in points if phase in v]
    checks={}
    def maxima(zz,field):
        out={}
        for _,d in zz:
            for k,z in d[field].items():out[k]=max(out.get(k,0.),z)
        return out
    for key,zz in layout.items():
        checks[key]=dict(n=len(zz),local_fail=[i for i,d in zz if not d['local']],
          zero_mask_fail=[i for i,d in zz if d['zero_exact']is False],
          nohook_seen=[i for i,d in zz if d['nohook']],
          nohook_fail=[i for i,d in zz if d['nohook']and any(
            not t['first']or not t['first_ids']or (t['own_same_width']and not t['own'])or t['kl_gap']>=1e-8
            for t in d['nohook'].values())],maxima=maxima(zz,'maxima'),logit_max=maxima(zz,'logit_max'),
          head_absmax=maxima(zz,'head_absmax'))
    return dict(count=len(pages),checks=checks,pairs=summary)


def collect(stage,tag,score_id=None,manifest=None,*,legacy_reference=None,slots=None):
    """Bounded on-disk inputs. Supply manifest={old_idx:{sha,qids,parent}} for scoring.
    Slots are physical iNNNN or probeN ordinals (not document ids). Never infer a missing slot.
    """
    assert tag in TAGS and stage in STAGES
    if score_id is not None and (stage=='Reg'or manifest is None):
        raise ValueError('need verified old parent manifest and complete generated rows')
    ix=list(range(STAGES[stage]))if slots is None else list(slots)
    assert len(set(ix))==len(ix)
    extra=[];by=defaultdict(list);parents=set();seen=set()
    for j in ix:
        f=_path(stage,tag,j)
        if not f.is_file():
            extra.append(j);continue
        raw=f.read_bytes()
        row=json.loads(raw);i=row['index'];src=row['src']
        assert type(i)is int and i not in seen
        seen.add(i)
        m=_item(manifest,i)
        if m is not None:
            assert m.get('sha',m.get('src'))==src and m['parent']not in parents
            parents.add(m['parent'])
            qids=m.get('ids',m.get('qids'))
            if 'qids'in row:assert row['qids']==qids
            if score_id is not None:assert isinstance(qids,list)and len(qids)==2
        old=_item(legacy_reference,i)
        if old is not None:assert old.get('src')==src and old['index']==i
        assert row.get('j',j)==j
        for key,a,b in _records(row,tag,stage):
            assert a['probe']==(stage=='Reg')
            item=dict(slot=j,index=i,src=src,sha=hashlib.sha256(raw).hexdigest(),
                      numeric=numeric(a,b,old),audit=_claims(row,stage,tag,key,a,b))
            if score_id is not None:
                item['scored']=ep.page(a,qids,score_id,nshift=b)
                if old is not None and 'legacy'in a:
                    item['scored']['legacy']['prior']=_saved_scores(item['scored'],old,qids,score_id)
            by[key].append(item)
    result=dict(tag=tag,stage=stage,missing=extra,complete=not extra and set(ix)==set(range(STAGES[stage])),
                scored=score_id is not None,groups={})
    for key,points in by.items():
        r=aggregate(points)
        r['pages']=points
        if len(points)!=len(ix):result['complete']=False
        if score_id is not None and result['complete']:
            r['graded']=ep.summary([q['scored']for q in points])
        result['groups'][key]=r
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('stage',choices=list(STAGES))
    cli.add_argument('tag',choices=list(TAGS))
    cli.add_argument('--slots',type=int,nargs='+')
    cli.add_argument('--full',action='store_true')
    args=cli.parse_args()
    d=collect(args.stage,args.tag,slots=args.slots)
    if not args.full:
        for z in d['groups'].values():z.pop('pages')
    print(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False))

