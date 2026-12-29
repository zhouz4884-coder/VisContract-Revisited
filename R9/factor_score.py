"""Parent-level contrasts, pooled only after aligning the exact same parents."""
from recheck import *
def run(dest,tags):
    p=Path(dest);p.mkdir()
    rec=[];cells=[];deltas=[];pooled=[];est=[]
    for model in tags:
        folder='Factor'+model
        env=c.read(S/folder/'env.json');a=env['plans'];rule=env['prior']
        assert env['proposal']==c.digest('factor9.zh.md')and env['script']==c.digest('factor9.py')
        w=rule['price'];unit=sum(w)/min(w)
        for j,ix in enumerate(c.SPLIT['side']):
            r=row(folder,j)
            assert r['src']==c.SPLIT['parents'][str(ix)]['sha']and r['qids']==c.SPLIT['parents'][str(ix)]['ids']
            for name,plan in a.items():
                k,label=name.split('-');layout,method=label.split('_')
                assert c.units(w,plan)==int(k)
                assert plan==(c.anchors(model,int(k))if layout=='old'else c.read('floors.json')[model][k]['floor_k'])
                stat=r['files'][name]
                assert stat['bytes']==r['files'][k+'-old_ls']['bytes']
                if model=='B'and method!='norm':
                    base=row('IPWrite',j)
                    alt={('old','ls'):'ls',('old','all'):'ip',('floor','ls'):'floor',('floor','all'):'both'}[layout,method]
                    assert base['files'][k+'_'+alt]==stat
                q=r['answers'][name];z=quality(r['qids'],q)
                rec.append(dict(page=ix,model=model,cap=int(k),rate=int(k)/(unit*2),layout=layout,method=method,bytes=stat['bytes'],sha=stat['sha'],key=c.identity(plan),
                    KL=np.mean(q['kl']),q1=z[0],q2=z[1],U=min(z)))
    import pandas as pd
    q=pd.DataFrame(rec)
    def add(group,rate,flag,rows):
        for ((l,m),g)in rows.groupby(['layout','method']):
            cells.append(dict(group=group,rate=rate,n=g.page.nunique(),layout=l,method=m,
                              **{k:float(g[k].mean())for k in ('U','q1','q2','bytes','KL')}))
        for metric in ['U','KL']:
            sign=1 if metric=='U'else -1
            s=rows.pivot_table(index='page',columns=['layout','method'],values=metric).loc[c.SPLIT['side']]*sign
            assert len(s)==24 and np.isfinite(s.values).all()
            old=s['old'];floor=s['floor']
            e=floor-old
            terms={'bare':e['ls'],'adjusted':e['all'],'norm':e['norm'],'substitution':e['ls']-e['all'],
                   'norm_substitution':e['ls']-e['norm'],'IP_base':old['all']-old['ls'],'IP_floor':floor['all']-floor['ls'],
                   'both_base':floor['all']-old['ls'],'IP_vs_norm':old['all']-old['norm']}
            for name,x in terms.items():
                n=x.values;adj=paired(n,'size',4)
                loo=np.array([np.delete(n,i).mean()for i in range(24)])
                delta=dict(group=group,rate=rate,metric=metric,ref=name,**adj,loo_low=loo.min(),loo_high=loo.max())
                if name=='substitution':
                    delta['std']=n.std(ddof=1);delta['abs_top2']=(np.sort(abs(n))[-2:].sum()/abs(n).sum()if abs(n).sum()>0 else 0.)
                    if metric=='U'and group in ['all','other']:est.extend(power(n,group+'_'+str(rate),K=2,delta=5))
                deltas.append(delta)
                if flag:
                    for j,v in enumerate(n):pooled.append(dict(group=group,rate=rate,metric=metric,term=name,page=c.SPLIT['side'][j],value=v))
    for rate,s in q.groupby('rate'):
        for tag,r in s.groupby('model'):add(tag,rate,False,r)
        if len(tags)>1:
            add('all',rate,True,s);add('other',rate,True,s[s.model!='B'])
    for name,panel in zip(('records','cells','contrasts','parent','power'),(rec,cells,deltas,pooled,est)):
        if panel:write(p,name,panel)
    print('verified',len(rec),len(cells),len(deltas))
if __name__=='__main__':run(*sys.argv[1:])