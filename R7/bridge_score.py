"""Same-target head calibration and support checks. Keep visual accounting independent by tariff."""
from file_score import *
import bridge_plan as bp
def score(tag):
    name='Gate'+tag;z,ref=prepare(name);e=z['env'];v=e['prior'];p=v['price'];h=v['heads']
    assert len(z['items'])==96 and e['bridge']==digest(P/'bridge.py') and e['bp']==digest(P/'bridge_plan.py')
    assert e['gates']==digest(P/'head_grad.py') and e['protocol_extra']==digest(P/'补充对照.md')
    assert e['alloc']==digest(P/'value_plan.py')
    plan,cap=bp.gates(v,e['scores']);assert plan==e['chosen']and cap==e['cap']
    assert [o['src']for o in ref['cal']]==[o['src']for o in e['scores']]
    assert all(o['anchors']==bp.anchor(o['n'])for o in e['scores'])
    paid=[]
    for a,X in plan.items():
        assert sum(p[j//h]//h for j in X)==cap
        paid.append(dict(tag=tag,key=a,heads=h,selected=' '.join(f'{j//h}.{j%h}'for j in X),tail_heads=sum(j//h==len(p)-1 for j in X),cap=cap))
    new=read('Build'+tag)['items'];rows=[]
    for i,(q,prev) in enumerate(zip(z['items'],new)):
        assert q['qid']==prev['qid']and q['src']==prev['src']and q['inputs']==prev['inputs']and q['duplicate']
        assert q['ranks']['div']==prev['ordering']['div']
        n=q['inputs']['n'];m=q['inputs']['m'];assert sorted(q['ranks']['exact'])==list(range(n))
        assignments,cost=bp.layouts(v,ref['policy']['measures'],n)
        assert assignments==q['layouts']and cost==q['bill']
        actions=bp.specs();masks={}
        for key,(kind,act) in actions.items():
            counts=assignments[act];cov=np.zeros(n,dtype=int)
            for j,c in enumerate(counts):
                ix=bp.indices(q['src'],n,kind,j,counts,q['ranks'],key_id)
                assert len(np.unique(ix))==c and 0<=min(ix)<=max(ix)<n
                cov[ix]+=p[j]
            assert cov.sum()==np.dot(p,counts)and np.count_nonzero(cov)==q['coverage'][key]
            if not key.startswith('local_'):assert cov.sum()==cost
            masks[key]=cov
        assert np.array_equal(masks['div_prev'],masks['div_last'])and np.array_equal(masks['exact_prev'],masks['exact_last'])
        assert bool((masks['cycle_flat']>0).all())
        assert q['answers']['div_last']==q['answers']['repeat']
        row=dict(tag=tag,image=q['src'],qid=q['qid'],N=n,total=n*sum(p),anchor_fee=4*sum(p)+(n-4)*cap,position_fee=cost,
                 local_fee=int(np.dot(p,assignments['local_shared'])))
        for k,a in q['answers'].items():
            row[k]=100*score_id(q['qid'],a['text']);row['cut_'+k]=int(not a['eos'])
        if q['native']:row['match']=int(q['native']==q['answers']['full'])
        rows.append(row)
    u=pd.DataFrame(rows);assert u.qid.is_unique and u.image.is_unique
    u.to_csv(R/(name+'_scores.csv'),index=False)
    s=dict(tag=tag,anchor_pct=100*u.anchor_fee.sum()/u.total.sum(),pct=100*u.position_fee.sum()/u.total.sum(),
           local_pct=100*u.local_fee.sum()/u.total.sum(),matched=int(u.match.sum()),checked=int(u.match.count()))
    cols=list(z['items'][0]['answers'])
    for k in cols:s[k]=u[k].mean();s['cut_'+k]=int(u['cut_'+k].sum())
    pairs=[('local_shared','local_private'),('div_flat','cycle_flat'),('div_last','cycle_flat'),('div_last','grid_last'),('div_last','ind_last'),('div_last','exact_last')]
    for x in ['div','exact','grid','ind','cycle']:
        pairs.extend([(x+'_last',x+'_'+y)for y in ('flat','equal','prev')])
    for x in ['raw','unit']:
        pairs.extend([(x+'_shared',x+'_writer'),(x+'_shared',x+'_abs'),(x+'_abs',x+'_writer')])
    for a,b in pairs:tab(s,a+'-'+b,(u[a]-u[b]).values,4)
    put(name+'_summary',dict(rows=[s],heads=paid))
    print(tag,{k:round(s[k],2)for k in ('anchor_pct','full','div_flat','div_equal','div_last','div_prev','cycle_flat','ind_last','exact_last','raw_writer','raw_shared','unit_writer','unit_shared','matched')})
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag)
    pool('Gate','bridge')
    choices=[r for f in sorted(R.glob('Gate?_summary.json'))for r in json.loads(f.read_bytes())['heads']]
    if choices:pd.DataFrame(choices).to_csv(R/'heads.csv',index=False)