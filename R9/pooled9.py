"""Within-model source contrast, then one paired vote per unique parent. Exploratory labels."""
import pandas as pd
from recheck import *
def do(d):
    q=pd.read_csv(d/'scores.csv')
    rows=[];differences=[];pows=[]
    for typ in ['U','KL']:
        x=q[q.model.isin(list('BENM'))].pivot(index='idx',columns=['model','k'],values=typ)
        assert len(x)==24
        sign=1 if typ=='U'else -1
        for mech in ['only','all','norm','other']:
            single=[]
            for k in 'BENM':
                base=sign*(x[k]['2_ls']-x[k]['1_ls'])
                adj=sign*(x[k]['2_'+mech]-x[k]['1_'+mech])
                single.append(np.stack((base,adj,base-adj),axis=1))
            panel=np.stack(single)
            assert np.isfinite(panel).all()
            for ids,label in [(range(4),'all'),([0,1],'4'),([2,3],'3n'),([1,2,3],'without_B')]:
                avg=panel[list(ids)].mean(0)
                for j,term in enumerate(['ls','corrected','interaction']):
                    z=avg[:,j]
                    r=dict(metric=typ,mode=mech,group=label,term=term,**paired(z,'v',4))
                    r.update(top2=abs(np.sort(abs(z))[-2:]).sum()/abs(z).sum()if any(z)else None,
                           no2=min((z.sum()-z[k]-z[l])/22 for k in range(24)for l in range(k)))
                    rows.append(r)
                    for ix,v in zip(x.index,z):differences.append(dict(metric=typ,mode=mech,group=label,term=term,page=ix,value=v))
                    if label=='all' and term=='interaction'and typ=='U':pows+=power(z,mech,K=4,delta=5)
    write(d,'pooled',rows);write(d,'diffs',differences);write(d,'power',pows)
if __name__=='__main__':do(Path(sys.argv[1]))