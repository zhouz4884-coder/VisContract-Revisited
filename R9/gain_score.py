"""Local-only scoring. Baseline, alternative scale, and action controls stay separate."""
from recheck import *
def task(tag,folder,summary,pairs,rows,checks):
    w,f,r=['Gain'+tag+n for n in ['write','fixed','read']]
    env=c.read(S/w/'env.json');arms=env['arms'];rule=env['prior']
    for o in [f,r]:
        u=c.read(S/o/'env.json')
        assert u['source']==c.digest(S/w/'env.json') and u['key']==tag and u['script']==env['script']
    assert len(env['cal'])==12
    G=rule['sources']['global'];prices=rule['price'];T=sum(prices)/min(prices)
    names={str(int(T*3)):'base',str(int(T*2.5)):'low'}
    by={k:[]for k in arms}
    for j,ix in enumerate(c.SPLIT['dev']):
        a,b,z=[row(k,j)for k in [w,f,r]]
        assert a['src']==b['src']==z['src']==c.SPLIT['parents'][str(ix)]['sha']
        assert z['qids']==c.SPLIT['parents'][str(ix)]['ids']
        assert set(z['answers'])==set(a['files'])==set(arms)
        if tag=='B':
            ref=row('Read54',j)
            for k,m in arms.items():
                hh=c.identity(m['plan'])
                if m['encoder']=='ls'and hh in ref['storage']:
                    assert a['files'][k]['sha']==ref['storage'][hh]['sha']
        for k,m in arms.items():
            cost=c.units(prices,m['plan'])
            assert a['files'][k]['bytes']==c.bill(rule,m['plan'],a['N'],a['s'])
            assert a['files'][k]['bytes']==a['files'][names.get(str(cost),'upper')+'_ls']['bytes']
            y=z['answers'][k];ans=quality(z['qids'],y)
            if k in z['checks']:
                single=z['checks'][k];one=quality(z['qids'],single)
                checks.append(dict(model=tag,name=k,page=ix,same=(y==single),batch=min(ans),solo=min(one),diff=min(ans)-min(one)))
            tt=[t['rows'][k]for t in b['turns']]
            vals=np.asarray([t['stats']for t in tt]);assert vals.shape==(2,len(rule['full']),3)
            sse=vals[:,:,1];den=vals[:,:,0];slope=vals[:,:,2]
            item=dict(model=tag,name=k,page=ix,bytes=a['files'][k]['bytes'],hash=a['files'][k]['sha'],cap=cost,
                rate=cost/(2*T),KL=np.mean([t['loss']for t in tt]),T1=tt[0]['loss'],T2=tt[1]['loss'],
                q1=ans[0],q2=ans[1],U=min(ans),matches=np.mean([t['same']for t in tt]),
                error=sse.sum()/den.sum(),bias=1+slope.sum()/den.sum(),first_mse=sse[:,0].sum()/den[:,0].sum(),first_slope=1+slope[:,0].sum()/den[:,0].sum(),
                second_mse=sse[:,1].sum()/den[:,1].sum(),cos2=a['angle']['base'][str(G[0])]['cos2'])
            by[k].append(item);rows.append(item)
    fields=['bytes','KL','T1','T2','q1','q2','U','matches','error','bias','first_mse','first_slope','second_mse','cos2']
    for k,v in by.items():
        h=arms[k]
        summary.append(dict(model=tag,method=k,bits=v[0]['rate'],n=len(v),**{z:values(by,k,z).mean()for z in fields}))
    def compare(first,second,part):
        assert np.all(values(by,first,'bytes')==values(by,second,'bytes'))
        x=values(by,first)-values(by,second)
        kl=values(by,second,'KL')-values(by,first,'KL')
        pairs.append(dict(model=tag,part=part,first=first,second=second,n=len(x),**paired(x,'U',4),
                **interval(kl,4,'dKL'),kl_win=int((kl>1.e-8).sum()),err_gain=(values(by,second,'error')-values(by,first,'error')).mean()))
    for cap,policy in names.items():
        root='f'+cap+'_';baseline=policy+'_ls'
        compare(root+'floor_k',baseline,policy)
        compare(root+'floor_k',root+'floor_v',policy)
        compare(root+'loc_k',root+'loc_v',policy)
        compare(root+'floor_k',root+'loc_k',policy)
        for k in arms:
            if k.startswith(root+'flip'):compare(root+'floor_k',k,policy)
        if root+'flat_k'in arms:compare(root+'flat_k',root+'flat_v',policy)
    for key,x in arms.items():
        name=x['base']
        if x['encoder']=='ls':continue
        compare(key,name+'_ls',name)
    compare('base_all','base_self','base')
    for k in ['base','low']:
        compare(k+'_ip',k+'_norm',k)
        compare(k+'_ip','f'+next(c for c,t in names.items() if t==k)+'_floor_k',k)
def main():
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False)
    summary=[];pairs=[];rows=[];checks=[]
    for k in 'BENM':
        if (S/('Gain'+k+'read')/'i0023.json').exists():task(k,d,summary,pairs,rows,checks)
    for t,r in zip(('summary','pairs','rows','checks'),(summary,pairs,rows,checks)):write(d,t,r)
    print(len(summary),len(pairs),len(rows),len(checks))
if __name__=='__main__':main()