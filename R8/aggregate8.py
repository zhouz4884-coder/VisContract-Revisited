"""Extra histories, per-image summaries and scope. Do not combine different corpora."""
from evaluate8 import *
def natural():
    frame=pd.concat([pd.read_csv(R/('Extra'+k+'_scores.csv'))for k in 'NMBE'])
    src=frame.groupby(['image','mode']).mean(numeric_only=True)
    h=src.xs('full',level='mode');q=src.xs('question_only',level='mode')
    assert len(h)==len(q)==64 and h.index.equals(q.index)
    summary=[]
    for k in ('full','flat','last','cal','qu33','qcredit','lowcal','u22','fisher','joint_rate'):
        z=dict(arm=k,with_history=h[k].mean(),question=q[k].mean(),blind=h.blind.mean())
        tab(z,'hist_change',(h[k]-q[k]).values,10);tab(z,'vs_text',(h[k]-h.blind).values,10)
        tab(z,'vs_full',(h[k]-h.full).values,10)
        summary.append(z)
    t=pd.DataFrame(summary);t.to_csv(R/'natural_summary.csv',index=False)
    print(t[['arm','with_history','hist_change','hist_change_family_lo','hist_change_family_hi']].round(2).to_string(index=False))
    v={}
    for a,b in [('qcredit','cal'),('qcredit','qu33'),('joint_rate','lowcal'),('fisher','u22'),('fisher','joint_rate')]:
        tab(v,a+'-'+b,(h[a]-h[b]).values,5)
    put('nat_diffs',v)
def mechanism():
    q=pd.concat([pd.read_csv(R/('Path'+k+'_scores.csv'))for k in 'NMBE'])
    tables=[];effects=[]
    for (tag,area),g in q.groupby(['tag','region']):
        d=g.groupby(['index','name'])[['total','base','query','lost','value','key','score','alpha','bound']].mean()
        assert len(d)==288
        norm=d.base.mean()
        sel=g[g.history=='fixed'].pivot(index='index',columns='name',values='overlap')
        for name,h in d.groupby(level='name'):
            m=h.mean()
            tables.append(dict(tag=tag,region=area,name=name,total=m.total,base=m.base,relative=m.total/norm,query=m['query'],bound=m.bound,score=m.score,
             alpha=m.alpha,key=m.key,value=m.value,overlap=sel[name].mean()))
        gain=d.score.unstack();delta=(gain.qcredit-gain.cal).values
        ids=np.argsort(sel.cal.values)
        rng=np.random.default_rng(81228)
        x=delta[ids[:48]];y=delta[ids[48:]]
        boot=x[rng.integers(0,48,size=(50000,48))].mean(1)-y[rng.integers(0,48,size=(50000,48))].mean(1)
        lo,hi=np.quantile(boot,[.025,.975]);effects.append(dict(tag=tag,region=area,low=x.mean(),high=y.mean(),delta=x.mean()-y.mean(),lo=lo,hi=hi))
    t=pd.DataFrame(tables);t.to_csv(R/'stress.csv',index=False)
    u=pd.DataFrame(effects);u.to_csv(R/'overlap.csv',index=False)
    print(t.query("region=='shared'")[['tag','name','base','total','relative','query','alpha']].round(4).to_string(index=False))
    print(u.query("region=='shared'").round(2).to_string(index=False))
if __name__=='__main__':
    if 'natural'in sys.argv:natural()
    if 'mechanism'in sys.argv:mechanism()