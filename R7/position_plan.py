"""Lossless accounting of row budgets. All methods start from the same post-projection features."""
import numpy as np,math,hashlib
from tight_plan import solve
def layouts(v,measures,N):
    p=v['price'];b=np.array(p)//min(p);g=v['sources']['global'];m=math.ceil(N/16)
    assert np.all(b[g]==b[g[0]])and np.all(b*min(p)==p)
    u=math.ceil(N/5);B=int(sum(b)*u);inc=B-m*int(sum(b))
    extra,res=divmod(inc,int(b[g[0]]))
    assert N-m<=extra<=(N-m)*len(g)
    out=dict(flat=[u]*len(p),cal=solve(measures['joint'],b,m,N,B))
    for k in ('equal','last','prev','back'):
        order=g[::-1]
        if k=='prev':order[:2]=order[1::-1]
        left=extra;x=[m]*len(p)
        for j,i in enumerate(order):
            n=min(N-m,left)if k=='back'or (j==0 and k!='equal')else math.ceil(left/(len(order)-j))
            x[i]+=n;left-=n
        assert not left and not res
        out[k]=x
    for x in out.values():assert min(x)>=m and max(x)<=N and sum(a*c for a,c in zip(p,x))==B*min(p)
    return out,B*min(p)
def maxmin(S):
    # Cosine distance. The initial pivot has the largest distance to its closest other row.
    D=1-S.copy();np.fill_diagonal(D,0.)
    first=np.partition(D,1,axis=1)[:,1].argmax()
    order=[];w=np.full(len(S),np.inf)
    for i in range(len(S)):
        j=int(first if not i else w.argmax());order.append(j)
        w=np.minimum(w,D[:,j]);w[j]=-np.inf
    return order
def logdet(K,block=16,pool=4,valid=None):
    # rank-one conditional Gram updates, B16 approximation as defined in TailKeep
    T=np.array(K,dtype=np.float64,copy=True)
    rem=np.ones(len(T),bool)if valid is None else np.array(valid,copy=True)
    order=[]
    while rem.any():
        b=min(block,int(rem.sum()));ids=np.flatnonzero(rem)
        poolids=ids[np.argsort(-np.diag(T)[ids],kind='stable')[:b*pool]]
        M=T[np.ix_(poolids,poolids)].copy()
        available=np.ones(len(M),bool);picks=[]
        for _ in range(b):
            j=int(np.argmax(np.where(available,M.diagonal(),-np.inf)))
            picks.append(int(poolids[j]));available[j]=False
            M-=np.outer(M[:,j],M[j,:])/(1+M[j,j])
        A=T[np.ix_(picks,picks)]+np.eye(b);cross=T[picks,:]
        T-=T[:,picks]@np.linalg.solve(A,cross)
        rem[picks]=False;order.extend(picks)
    return order
def unitgram(x):
    x=np.asarray(x,np.float32);m=np.linalg.norm(x,axis=1,keepdims=True)
    assert m.min()>0 and np.isfinite(x).all()
    v=x/m;S=np.clip(v@v.T,-1,1)
    np.fill_diagonal(S,1.)
    return S
def rank(x):
    S=unitgram(x)
    return {'div':maxmin(S),'det':logdet(S)}
def check():
    rng=np.random.default_rng(1234)
    for n in [5,13,34,66,89]:
        X=rng.normal(size=(n,14));X/=np.linalg.norm(X,axis=1,keepdims=True)
        K=X@X.T;np.fill_diagonal(K,1.);order=logdet(K)
        assert sorted(order)==list(range(n))
        for h in range(0,n,16):
            pool=[];b=min(16,n-h)
            for j in range(h,h+b):
                A=np.eye(X.shape[1])+X[order[:j]].T@X[order[:j]]
                var=(X*(np.linalg.inv(A)@X.T).T).sum(1)
                if not pool:pool=sorted((i for i in range(n)if i not in order[:j]),key=lambda i:(-round(var[i],11),i))[:4*b]
                assert var[order[j]]>=max(var[pool])-1e-10 and order[j]in pool,(n,h,j,order[j],max(var[pool])-var[order[j]])
                pool.remove(order[j])
        D=1-X@X.T;np.fill_diagonal(D,np.inf);idx=maxmin(X@X.T)
        assert idx[0]==D.min(1).argmax()
        for j in range(1,n):
            candidates=[i for i in range(n)if i not in idx[:j]]
            assert idx[j]==max(candidates,key=lambda i:min(D[i,idx[:j]]))
    print('direct inverse and max-min checks passed')
if __name__=='__main__':check()