"""Same-shape robustness, independent shape regression on historic menu, and sign diagnostics."""
from offline10 import *
import pandas as pd
def run(root,grade):
    p=Path(root)/'controls';p.mkdir()
    repeated=[];stats=[];costs=[]
    for t in 'BM':
        for j,m in enumerate(W['dev']):
            a=rd(S/('Pay'+t)/f'i{j:04d}.json')
            y=rd(S/('Second'+t)/f'i{j:04d}.json')['results']['1.25']
            assert a['src']==m['src']and a['qids']==m['qids']
            for k,z in a['files'].items():
                assert z==y['files'][k]
                left=y['answers'][k];right=a['answers'][k]
                repeated.append(dict(model=t,j=j,index=m['i'],arm=k,same=left['first']==right['first']and left['own']==right['own'],
                                 width=a['log']['maxlen'],bytes=z['bytes'],previous=score(grade,left,m['qids'])['U'],**score(grade,right,m['qids'])))
    z=pd.DataFrame(repeated)
    for t in ['B','M','BM']:
        for measure in ['U','previous','kl']:
            g=z[z.model.isin(list(t))].pivot_table(index='j',columns='arm',values=measure)*(-1 if measure=='kl'else 1)
            for met in ['LS','IP']:
                x=[g[k+'_'+met]for k in ('J','addK','rest','F')]
                a,r,b,f=x
                for name,u in [('K',r-a),('rest',b-a),('K_given_rest',f-b),('rest_given_K',f-r),('joint',f-a),('nonlinear',f-r-b+a)]:
                    stats.append(dict(model=t,read=met,metric=measure,contrast=name,**boot(u.values)))
    records(p,'all_funding',repeated);records(p,'funding_effects',stats)
    hist=[]
    for j in range(12):
        u=rd(S/'PriorSolo'/f'i{j:04d}.json')
        for v in u['values']:
            i=v['i'];k,b=v['action']
            for it,(old,solo,batch) in enumerate(zip(v['old'],v['solo'],v['batch'])):
                hist.append(dict(j=j,s=i,k=k,v=b,step=it,old=old,solo=solo,batch=batch,err=abs(solo-old),shift=abs(batch-solo)))
    records(p,'cf_numeric',hist)
    h=pd.DataFrame(hist);pts=h.groupby(['j','s','k','v'])[['old','solo','batch']].mean().groupby(['s','k','v']).mean()
    sw={}
    for col in ['old','solo','batch']:
        prices=rd(safe('R9/results/Fit/c54/meta.json'))['width']
        task={0:(0.,())}
        for i,w in enumerate(prices):
            updated={}
            for (k,v),val in pts.loc[i,col].items():
                for z,(score0,prev)in task.items():
                    now=z+w*(k+v)
                    if now<=54:updated[now]=min(updated.get(now,(1e12,())),(score0+val,prev+((k,v),)))
            task=updated
        sw[col]=[list(map(int,x))for x in task[54][1]]
    write(p/'cf_layouts.json',dict(layouts=sw,n_single=len(h.groupby(['j','s','k','v'])),terms=len(hist),max_original=float(h.err.max()),max_shape=float(h['shift'].max())))
    print('CF',sw['solo']==sw['old'],sw['batch']==sw['old'],h.err.max(),h['shift'].max())
    print('Funding changed',sum(not x['same']for x in repeated))
    raw=pd.read_csv(Path(root)/'predict/b3_pairs.csv')
    signs=raw.query("codec=='rot' and group=='DEV'and tag!='Q' and rate==1.25")
    m=signs.pivot(index=['tag','id'],columns='metric',values='predict_interaction')
    m=np.sign(m.where(abs(m)>1.e-10,0)).astype(int)
    m['truth']=np.sign(signs.query("metric=='alpha'").set_index(['tag','id']).true_interaction).astype(int)
    m.to_csv(p/'signs.csv')
if __name__=='__main__':run(sys.argv[1],answers())