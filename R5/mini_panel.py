"""Report all prespecified storage-matched alternatives and old references by source; pair by parent/image."""
import pandas as pd,numpy as np
from probe_summary import j,ci,R,sha
from board import cij
def main():
    y=pd.read_csv(R/'mini_scores.csv');z=pd.read_csv(R/'mini_bytes.csv')
    assert y.qid.is_unique and len(y)==480 and z.image.is_unique and len(z)==384
    assert set(y.image)==set(z.image)
    pairs=[(m,k)for m in ['global5','sqrt']for k in ['left','last','flat','calibrated','all','bf']]+[('sqrt','global5')]
    result=[];book=[]
    for label,f in y.groupby('task'):
        assert f.groupby('image').size().nunique()==1
        q=z[z.task==label];assert q.image.nunique()==f.image.nunique()
        methods=['global5','sqrt','left','last','flat','calibrated','all','bf']
        for m in methods:
            a=f.groupby('image')[m].mean().values
            book.append(dict(task=label,method=m,images=len(q),questions=len(f),score=a.mean(),bytes=int(q['bytes_'+m].median()),
                       fraction=float(q['bytes_'+m].sum()/q.bytes_bf.sum()),trunc=int(f['trunc_'+m].sum())))
        n=f.image.nunique();indices=np.random.default_rng(20261228).integers(n,size=(50000,n))
        for m,k in pairs:
            u=f[m]-f[k];v=u.groupby(f.image).mean().values
            d=dict(task=label,method=m,baseline=k,pages=n,nq=len(f),up=int((u>1e-8).sum()),down=int((u< -1e-8).sum()))
            cij(d,'gap',ci(v))
            alpha=.025/(3*len(pairs))
            d['simlo'],d['simhi']=np.quantile(v[indices].mean(1),[alpha,1-alpha])
            result.append(d)
    a=pd.DataFrame(result);a.to_csv(R/'mini_contrasts.csv',index=False)
    pd.DataFrame(book).to_csv(R/'mini_budget.csv',index=False)
    print(a[(a.method=='sqrt')&a.baseline.isin(['flat','calibrated','global5'])].round(3).to_string(index=False))
if __name__=='__main__':main()