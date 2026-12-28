"""Exact algebra on the historical audit cube. Not used to choose blocks in the new models."""
from pathlib import Path
from itertools import combinations
import numpy as np,json,hashlib,math
D=Path(__file__).parent;P=D/'results'
def evaluate(y,n,k):
    idx=np.arange(1<<n)
    x=np.column_stack([(idx>>i)&1 for i in range(n)])
    low=idx[x.sum(1)==k];d=x[low]
    a=y[1<<np.arange(n)]-y[0];b=y[-1]-y[(1<<n)-1-(1<<np.arange(n))]
    tau=(k-1)/(n-2);w=a+tau*(b-a)
    t=y.copy()
    for i in range(n):
        ix=idx[((idx>>i)&1).astype(bool)];t[ix]-=t[ix^(1<<i)]
    assert np.allclose(y[-1],t.sum())
    cc=(t[:,None]*x*(x.sum(1)>=2)[:,None]).sum(0)
    assert np.allclose(cc,b-a)
    theta=np.linalg.lstsq(np.column_stack([np.ones(len(d)),d]),y[low],rcond=None)[0][1:]
    match={}
    for i,j in combinations(range(n),2):
        common=low[(d[:,i]==1)&(d[:,j]==0)]
        marginal=np.mean(y[common]-y[common^(1<<i)^(1<<j)])
        assert np.isclose(marginal,theta[i]-theta[j])
        predicted=w[i]-w[j]
        # A term exclusive to i with q other blocks appears with its hypergeometric inclusion probability.
        proj=0.;bound=0.
        for mask,coef in enumerate(t):
            sign=x[mask,i]-x[mask,j]
            if not sign:continue
            order=int(x[mask].sum()-1)
            p=math.comb(k-1,order)/math.comb(n-2,order)
            proj+=sign*p*coef
            if order>=2:bound+=(tau-p)*abs(coef)
        assert np.isclose(proj,marginal)
        assert abs(marginal-predicted)<=bound+1e-8
        match[f'{i}-{j}']=[float(marginal),float(predicted),float(bound)]
    def pick(z):return int(sum(1<<i for i in np.argsort(z,kind='stable')[:k]))
    m=int(low[np.argmin(y[low])])
    selected={name:dict(mask=pick(score),gap=float(y[pick(score)]-y[m])) for score,name in [(a,'single'),(b,'rescue'),(w,'weighted'),(theta,'bestadd')]}
    return dict(k=k,chosen=selected,opt=m,kl=float(y[m]),differences=match,
        signs_correct=sum(np.sign(a)==np.sign(b) for a,b,c in match.values()).item(),
        RMSE=float(np.mean([(a-b)**2 for a,b,c in match.values()])**.5))
def run():
    f=D.parent/'R4/scores/CubeD.json';d=json.loads(f.read_bytes())
    y=np.mean([np.mean(r['tables']['kl'],axis=0) for r in d['items']],axis=0)
    ref=[evaluate(y,7,k) for k in range(1,7)]
    for z in ref:print(z['k'],z['signs_correct'],z['chosen']['weighted'],z['chosen']['single'])
    rng=np.random.default_rng(52193)
    for n,k in [(6,3),(7,3),(9,4)]:
        bits=np.array([[(z>>i)&1 for i in range(n)] for z in range(1<<n)])
        for repeat in range(10):
            h=rng.normal(size=(n,n));v=rng.normal(size=n)
            y=np.einsum('bi,ij,bj->b',bits,h,bits)+bits@v+3.
            assert evaluate(y,n,k)['RMSE']<1e-10
    obj=dict(sha=hashlib.sha256(f.read_bytes()).hexdigest(),historical=ref,synthetic_quadratic=30)
    (P/'exchange_audit.json').write_text(json.dumps(obj,indent=1)+'\n')
if __name__=='__main__':run()
