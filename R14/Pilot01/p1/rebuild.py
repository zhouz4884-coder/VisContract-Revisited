"""R14-P1 anonymous reproducibility: python -B rebuild.py
Only named anonymous files are read. --emit writes new, non-conflicting summaries."""
import collections as co
from pathlib import Path
import hashlib, math, statistics, json, csv, io, sys
D=Path(__file__).resolve().parent
ARMS=('12','LLH','21','22')
MODELS='BENMQ'
NAMES=dict(B='Gemma 4 E2B',E='Gemma 4 E4B',N='Gemma 3n E2B',M='Gemma 3n E4B',Q='Qwen2.5-VL-7B')
CLASSES='correct cut empty format other_question comp_candidate ambiguous visible_other char_candidate unknown'.split()
GROUPS=['candidate','not_detected','unknown']
mean=statistics.mean
def H(b):return hashlib.sha256(b).hexdigest()
def get(f,expected=None):
    p=D/f
    assert p.resolve()==p and not p.is_symlink()
    b=p.read_bytes()
    if expected:assert H(b)==expected, f
    return b
def rows(name,digest):
    return list(csv.DictReader(io.StringIO(get(name,digest).decode())))
def read(name,digest=None):return json.loads(get(name,digest))
def out(name,b):
    p=D/name
    if '--emit' in sys.argv and not p.exists():
        with p.open('xb') as f:f.write(b)
    assert get(name)==b,name
def table(name,a):
    s=io.StringIO(newline=''); w=csv.DictWriter(s,fieldnames=list(a[0]),lineterminator='\n')
    w.writeheader();w.writerows(a);out(name,s.getvalue().encode())
def dump(o):
    return json.dumps(o,ensure_ascii=False,sort_keys=True,indent=1,allow_nan=False).encode()
def ratio(n,d):return round(n/d,8) if d else None
def avg(a):return round(mean(a),8) if a else None
def frame():
    a=read('p1.binding.json')
    b=read('blind.seal.json',a['tables'])
    c=read('strata.seal.json',b['strata'])
    d=read('corroboration.seal.json')
    assert H(get('p1.binding.json'))==d['source']
    assert H(get('supplement.lock.json'))==d['protocol']
    assert H(get('p1.lock.json'))==a['approval']==b['lock']==c['lock']
    assert a['design']==b['design']==c['design']
    assert a['n']==1920 and a['verified_raw_page_receipts']==240
    params={(int(r['j']),int(r['turn'])):r for r in rows('strata.csv',c['sha'])}
    assert set(params)=={(j,t) for j in range(48) for t in (1,2)}
    group={}
    for j in range(48):
        levels={params[j,t]['layer'] for t in (1,2)}
        group[j]='candidate' if 'candidate' in levels else 'unknown' if 'unknown' in levels else 'not_detected'
    labels={int(r['blind_id']):r for r in rows('blind_labels.csv',b['labels'])}
    supp={int(r['blind_id']):r for r in rows('corroboration.csv',d['sha'])}
    review={int(r['blind_id']):r for r in rows('review.csv',b['review'])}
    assert len(labels)==b['n_labels']==d['n'] and set(labels)==set(supp)
    assert len(review)==b['n_review']
    for cls in CLASSES:
        ids=sorted(k for k,r in labels.items() if r['primary']==cls)
        chosen=ids[:math.ceil(len(ids)/5)]
        assert chosen==sorted(i for i in review if review[i]['primary']==cls)
    for i,r in labels.items():
        assert int(r['reviewed'])==(i in review)
        assert r['primary'] in CLASSES
        if i in review:assert review[i]['distance_agreement']=='1' and review[i]['review']==r['secondary']
        assert int(r['comp'])==(r['primary']=='comp_candidate')
        s=supp[i]
        assert int(s['stable_proxy'])==int(not int(s['short']) and not int(s['excluded']) and
            not int(s['multi']) and not int(s['target_multi']) and int(s['aligned'])>=2)
    p={}
    for r in rows('paired.csv',a['pairs']):
        k=int(r['blind_id']);n=labels[k];s=supp[k];m,j,t,h=r['model'],int(r['j']),int(r['turn']),r['arm']
        assert (m,j,t,h) not in p
        score,soft=float(r['anls']),float(r['soft'])
        assert 0<=score<=soft<=100 and score==(soft if soft>50 else 0)
        assert (score==100)==bool(int(n['correct']))
        assert t!=1 or not int(r['history_changed'])
        p[m,j,t,h]=dict(id=k,j=j,t=t,anls=score,soft=soft,cls=n['primary'],stratum=params[j,t]['layer'],
            group=group[j],correct=int(n['correct']),cut=int(n['cut']),empty=int(n['empty']),comp=int(n['comp']),
            short=int(s['short']),target=int(n['target_hit']),has_text=int(n['exact_hit'])>0,
            multi=int(n['exact_hit'])==2,visible=int(s['visible'])>0,wide_target=int(s['target_visible'])>0,
            wide_target_unique=int(s['target_unique'])>0,both=int(s['both'])>0,same_form=int(s['same_form'])>0,
            aligned=int(s['aligned'])>0,proxy=int(s['stable_proxy']),strict=int(s['strict'])>0,
            history=int(r['history_changed']),changed=int(r['normalized_changed']),first=int(r['first_text_changed']))
    assert set(p)=={(m,j,t,a) for m in MODELS for j in range(48) for t in (1,2) for a in ARMS}
    assert {r['id'] for r in p.values()}==set(labels)
    return p,dict(strata_questions=dict(co.Counter(x['layer'] for x in params.values())),
                strata_parents=dict(co.Counter(group.values())),quality=sum(int(r['quality']) for r in params.values()),
                secondary_strata_agree=sum(r['layer']==r['secondary'] for r in params.values()),
                labels=len(labels),by_class=dict(co.Counter(x['primary'] for x in labels.values())),
                blind_review=len(review),secondary_match=sum(x['primary']==x['review'] for x in review.values()),
                full_secondary_match=sum(x['primary']==x['secondary'] for x in labels.values()),
                supplement_n=len(supp),official_answers=len(p),pages=48,receipt_checks=240)
def counts(rs):
    wrong=[r for r in rs if not r['correct']]
    single=[r for r in rs if r['cls']=='visible_other']
    d=dict(n=len(rs),wrong=len(wrong),parents=len(set(r['j'] for r in rs)),
        candidate_parents=len(set(r['j'] for r in rs if r['comp'])),
        proxy_parents=len(set(r['j'] for r in rs if r['proxy'])))
    d.update({k:sum(x['cls']==k for x in rs) for k in CLASSES})
    d.update(competitive_verified=None,candidate_rate=ratio(d['comp_candidate'],len(rs)),candidate_doc_rate=ratio(d['candidate_parents'],d['parents']),
        candidate_among_wrong=ratio(d['comp_candidate'],len(wrong)),mean_anls=avg([x['anls'] for x in rs]))
    d.update({'wrong_'+k:sum(int(x[k]) for x in wrong) for k in 'target has_text multi visible wide_target wide_target_unique both same_form aligned proxy'.split()})
    d.update(single_recheck=len(single),single_proxy=sum(x['proxy'] for x in single),single_short=sum(x['short'] for x in single))
    return d

def contrasts(pairs):
    out=dict(n=len(pairs),answers_improved=sum(r['correct'] and not l['correct'] for l,r in pairs),
            answers_worse=sum(l['correct'] and not r['correct'] for l,r in pairs))
    for f in ['comp','proxy']:
        out[f+'_net_removed']=sum(l[f]-r[f] for l,r in pairs)
        out[f+'_to_correct']=sum(l[f] and r['correct'] for l,r in pairs)
        out[f+'_from_correct']=sum(l['correct'] and r[f] for l,r in pairs)
        out[f+'_to_other_wrong']=sum(l[f] and not r[f] and not r['correct'] for l,r in pairs)
        out[f+'_from_other_wrong']=sum(not l[f] and not l['correct'] and r[f] for l,r in pairs)
        out[f+'_stable']=sum(l[f] and r[f] for l,r in pairs)
        assert out[f+'_net_removed']==out[f+'_to_correct']-out[f+'_from_correct']+out[f+'_to_other_wrong']-out[f+'_from_other_wrong']
    out.update(q2_history_diff=sum(r['history'] for _,r in pairs),
        q2_changed_after_history_diff=sum(r['history'] and r['changed'] for _,r in pairs),
        q2_changed_history_fixed=sum(r['t']==2 and not r['history'] and r['changed'] for _,r in pairs),
        q2_first_answer_text_diff=sum(r['t']==2 and r['first'] for _,r in pairs))
    return out
def run():
    assert __debug__
    p,stats=frame()
    rates=[];trans=[];pages=[];by_group=[];effects=[];classes=[]
    combined={}
    for arm in ARMS:
        combined[arm]=counts([r for (m,j,t,h),r in p.items() if h==arm])
        if arm!='12':
            combined[arm].update(contrasts([(p[m,j,t,'12'],v) for (m,j,t,h),v in p.items() if h==arm]))
        for m in MODELS:
            group=co.defaultdict(list)
            for j in range(48):
                a,b=(p[m,j,i,arm] for i in (1,2));l,r=(p[m,j,i,'12'] for i in (1,2))
                u=min(a['anls'],b['anls']);u0=min(l['anls'],r['anls'])
                row=dict(model=m,j=j,arm=arm,group=a['group'],u=u,u12=u0,delta=u-u0,
                         batch='DEV2' if j<24 else 'DEV1',any_comp=int(bool(a['comp'] or b['comp'])),
                         any_proxy=int(bool(a['proxy'] or b['proxy'])),changed_history=b['history'])
                pages.append(row); group[row['group']].append(row)
            ud={}
            for layer in GROUPS:
                table0=group[layer];ud[layer]=avg([x['delta'] for x in table0])
                by_group.append(dict(model=m,arm=arm,group=layer,n=len(table0),u=avg([x['u'] for x in table0]),delta_u=ud[layer],
                    wins=sum(x['delta']>0 for x in table0),losses=sum(x['delta']<0 for x in table0)))
            effects.append(dict(model=m,arm=arm,delta_candidate=ud['candidate'],delta_not_detected=ud['not_detected'],
                           difference=(round(ud['candidate']-ud['not_detected'],8) if None not in ud.values() else None),
                           descriptive_only=1))
            for t in [1,2,0]:
                pairs=[(p[m,j,q,'12'],p[m,j,q,arm]) for j in range(48) for q in (1,2) if not t or q==t]
                rates.append(dict(model=m,arm=arm,turn=t,**counts([x for _,x in pairs])))
                if arm!='12':
                    trans.append(dict(model=m,arm=arm,turn=t,**contrasts(pairs)))
                    if not t:
                        matrix=co.Counter((x['cls'],y['cls']) for x,y in pairs)
                        classes.extend(dict(model=m,arm=arm,from12=x,to=y,n=n) for (x,y),n in sorted(matrix.items()))
    anchor={}
    for name,arms in [('LLH',['LLH']),('21',['21']),('union',['LLH','21']),('any_drop',['LLH','21'])]:
        hits={(r['model'],r['j']) for r in pages if r['arm'] in arms and (r['delta']<0 if name=='any_drop' else r['delta']>0)}
        anchor[name]=[len(hits),len({k[1] for k in hits})]
    assert anchor==dict(LLH=[40,29],**{'21':[56,32]},union=[63,33],any_drop=[28,20])
    stats.update(historical_anchors=anchor,exposure_counts_by_arm=combined)
    for name,items in [('rates',rates),('transitions',trans),('type_transitions',classes),('pages',pages),
                       ('strata_by_model',by_group),('strata_difference',effects)]:table(name+'.csv',items)
    out('results.json',dump(stats))
    print('verified',stats['official_answers'],stats['labels'],stats['blind_review'],anchor)
if __name__=='__main__':run()

