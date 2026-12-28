"""Check weighted per-position identity, including the DivPrune prefix and level transitions."""
from file_score import *
from density_plan import schedules
def score(tag):
    name='Quota'+tag;z,ref=prepare(name);e=z['env'];m=e['prior']
    assert e['test']==digest(P/'density.py') and e['supply']==digest(P/'density_plan.py') and e['margin']==digest(P/'行数反证.md')
    old=read('Build'+tag)
    p=m['price'];g=m['sources']['global'];data=[];assert len(z['items'])==96
    for i,(r,v)in enumerate(zip(z['items'],old['items'])):
        assert r['qid']==v['qid'] and r['inputs']==v['inputs'] and r['rank']==v['ordering']['div']and r['src']==v['src']
        N=r['inputs']['n'];a=schedules(m,N);assert a==r['rows']and r['dup']
        s=dict(tag=tag,image=r['src'],qid=r['qid'],dense=N*sum(p))
        assert r['answers']['duplicate']==r['answers']['q1last']
        for k,x in r['answers'].items():s[k]=score_id(r['qid'],x['text'])*100;s['cut_'+k]=int(not x['eos'])
        if r['native']:s['same']=int(r['native']==r['answers']['full'])
        for k in range(1,4):
            x='q'+str(k);n=(k*N+3)//4
            assert a[x+'last'][g[-1]]==N and a[x+'prev'][g[-2]]==N
            f=lambda y:np.sum([b*(np.arange(N)<c) for b,c in zip(p,a[x+y])],axis=0)
            assert np.array_equal(f('last'),f('prev')) and f('last').sum()==f('equal').sum()
            assert all(a[x+'last'][j]==n for j in g[:-1])
            s[x+'fee']=int(f('last').sum())
            for c in ['prev','equal']:s[x+'_'+c]=s[x+'last']-s[x+c]
        s['effect_size_change']=s['q1_prev']-s['q3_prev']
        s['advantage_change']=s['q1_equal']-s['q3_equal']
        data.append(s)
    u=pd.DataFrame(data);assert u.image.is_unique and u.qid.is_unique and u.same.count()==8
    u.to_csv(R/(name+'_scores.csv'),index=False)
    d=dict(tag=tag,same=int(u.same.sum()),checked=int(u.same.count()),full=float(u.full.mean()),reference=float(u.reference.mean()))
    for k in range(1,4):
        x='q'+str(k);d[x+'pct']=100*u[x+'fee'].sum()/u.dense.sum()
        for c in ['last','prev','equal']:
            d[x+c]=float(u[x+c].mean());d['cut_'+x+c]=int(u['cut_'+x+c].sum())
        for c in ['prev','equal']:tab(d,x+'_'+c,u[x+'_'+c].values,4)
    for c in ['effect_size_change','advantage_change']:tab(d,c,u[c].values,4)
    print(tag,{k:round(d[k],2)for k in ('q1_prev','q2_prev','q3_prev','effect_size_change','effect_size_change_family_lo','effect_size_change_family_hi','q1_equal','q2_equal','q3_equal')})
    put(name+'_summary',dict(rows=[d]))
if __name__=='__main__':
    for tag in sys.argv[1:]:score(tag)
    pool('Quota','density')