"""Rebuild row tariffs and compare identical-position policies only within a given batch shape."""
from summary7 import *
from prior import key_id
import position_plan as pp
from tight_plan import solve
def audit(r,p,meas,build):
    x=r['inputs'];n,m=x['n'],x['m'];fee=p['price'];g=p['sources']['global']
    assert m==(n+15)//16 and x['length']-x['end']<65
    rows=r['rows'];z,B=pp.layouts(p,meas,n)
    for k,v in z.items():assert v==rows[k]
    assert B==sum(fee)*math.ceil(n/5)
    swap=g[:-1]+p['sources']['equal_cost'][-fee[g[-1]]//min(fee):]
    for f,ix in [('intact',g),('swap',swap)]:assert rows[f]==[n if j in ix else m for j in range(len(fee))]
    assert np.dot(rows['intact'],fee)==np.dot(rows['swap'],fee)
    if build:
        for k in ['writer','read']:
            cost=min(fee)
            assert rows[k]==solve(meas[k],[w//cost for w in fee],m,n,B//cost)
    else:
        assert r['dup']and r['answers']['div_last']==r['answers']['duplicate']
        assert r['ordering']['rand']==np.random.default_rng(key_id(r['src'],0)).permutation(n).tolist()
    for k,v in r['ordering'].items():
        if k=='grid':assert v==np.floor((np.arange(m)+.5)*n/m).astype(int).tolist()
        else:assert sorted(v)==list(range(n))
    for k,(order,layout,comp)in r['opts'].items():
        x=rows[layout]
        assert min(x)>=m and max(x)<=n
        assert order in r['ordering']or order=='ind'
        if k=='full':continue
        if k=='duplicate':assert (order,layout,comp)==('div','last',0);continue
        assert k.startswith(order+'_'+layout)
        assert bool(comp)==(layout in ('intact','swap') or k.endswith('_log')or order=='ind')
        if layout not in ('intact','swap'):assert np.dot(x,fee)==B
    assert rows['full']==[n]*len(fee)
    return B
def analyze(tag):
    name='Pos'+tag;z,ref=prepare(name);h=z['env'];v=h['prior']
    assert h['script']==digest(P/'visual.py')and h['algorithm']==digest(P/'position_plan.py')and h['solver']==digest(P/'tight_plan.py')
    assert h['protocol']==digest(P/'选位预案.md')
    for r in z['items']:audit(r,v,ref['policy']['measures'],False)
    f=gradepanel(z)
    names=list(z['items'][0]['answers']);pairs=[]
    for k in ('rand','grid','energy','tail','div','det'):
        f[k+'_gap']=f[k+'_intact']-f[k+'_swap']
        pairs.append((k+'_intact',k+'_swap',4))
        if k!='rand':pairs.extend([(k+'_gap','rand_gap',4),(k+'_swap','rand_swap',4)])
    for k in ('div','det','ind'):
        pairs.extend([(k+'_last',k+'_'+a,4)for a in (('flat','equal','prev','cal','back','last_log','flat_log')if k!='ind'else('flat','equal','cal'))])
        if k!='ind':
            pairs.extend([(k+'_last_log',k+'_flat_log',4),(k+'_last_log',k+'_equal_log',4),(k+'_last_log','ind_last',4)])
    a=roll(name,f,names,pairs)
    for x in a:print(tag,x['task'],{n:round(x[n],2)for n in ('full','rand_swap','div_swap','div_intact','div_flat','div_equal','div_last','div_back','div_cal','div_last_log','ind_last')})
if __name__=='__main__':
    for k in sys.argv[1:]:analyze(k)
    pool('Pos','positions')