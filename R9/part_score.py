from recheck import *
def run(d,tags='BENM'):
    d=Path(d);d.mkdir(exist_ok=False)
    stats=[];contrasts=[];vals=[];audit=[]
    for tag in tags:
        name='Partition9'if tag=='B'else 'Part'+tag
        env=c.read(S/name/'env.json')
        assert env['source']==c.digest(S/('IPWrite'if tag=='B'else 'Factor'+tag)/'env.json')
        methods=env['names']
        by={k:[]for k in methods}
        for j,idx in enumerate(c.SPLIT['side']):
            a=row(name,j)
            assert idx==a['index']and a['src']==c.SPLIT['parents'][str(idx)]['sha']
            assert a['qids']==c.SPLIT['parents'][str(idx)]['ids']
            assert a['answers']['no_op']==a['answers']['old']==a['answers']['old_copy']
            assert a['answers']['full']==a['answers']['full_copy']
            for k in methods:
                y=a['answers'][k];q=quality(a['qids'],y)
                v=dict(model=tag,idx=idx,key=k,KL=np.mean(y['kl']),first=q[0],second=q[1],U=min(q))
                vals.append(v);by[k].append(v)
            m=np.array(a['errors'])
            audit.append(dict(model=tag,idx=idx,err_ls=m[:,1].max(),err_adj=m[:,2].max()))
        for k,v in by.items():stats.append(dict(model=tag,arm=k,**{t:values(by,k,t).mean()for t in ('KL','first','second','U')}))
        for metric in ['U','KL']:
            def y(k):return values(by,k,metric)*(-1 if metric=='KL'else 1)
            for k,v in [('mass',y('mass')-y('old')),('shape',y('shape')-y('old')),('mass_minus_shape',y('mass')-y('shape')),
                        ('gain',y('end')-y('old')),('error',y('joint')-y('end')),('interaction',y('joint')-y('shape')-y('mass')+y('old')),
                        ('check',y('cc10')-y('cc01')),('raw_ls',y('cc00')-y('old')),('raw_adj',y('cc11')-y('end'))]:
                contrasts.append(dict(model=tag,key=k,metric=metric,**paired(v,'value',4)))
    for metric in ['U','KL']:
        def v(k):return np.array([r[metric]for r in vals if r['key']==k]).reshape(len(tags),24).mean(0)*(-1 if metric=='KL'else 1)
        for k,t in [('mass_minus_shape',v('mass')-v('shape')),('mass',v('mass')-v('old')),('shape',v('shape')-v('old')),
                    ('check',v('cc10')-v('cc01')),('gain',v('end')-v('old')),('error',v('joint')-v('end'))]:
            contrasts.append(dict(model='all',key=k,metric=metric,**paired(t,'value',4)))
    for k,r in zip(('cells','contrasts','scores','numerics'),(stats,contrasts,vals,audit)):write(d,k,r)
if __name__=='__main__':run(*sys.argv[1:])