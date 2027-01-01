from itertools import permutations,product,combinations
from pathlib import Path
import numpy as np,json,sys,hashlib
perm=list(permutations(range(4)))
idx=np.arange(4)
cycles=[c for l in range(2,5)for c in permutations(range(4),l)if min(c)==c[0]]
def cycle_cost(x):
    x=np.array(x,dtype='float64')
    return np.stack([(x[...,c,c]-x[...,c,c[1:]+c[:1]]).mean(-1) for c in cycles],axis=-1)
def details(x):
    s=np.array(x,dtype='float64')
    u=np.diagonal(s,axis1=-2,axis2=-1)
    d=u[...,None]-s
    d[...,idx,idx]=np.inf
    margins=d.min(-1)
    cyc=cycle_cost(s)
    return margins,cyc.min(-1),cyc
def align(z,y):
    assert z.shape[-2:]==(4,4) and (np.sort(y,axis=-1)==idx).all()
    return np.take_along_axis(z,y[...,None,:],axis=-1)
def ctr(z):return z-z.mean(-2,keepdims=True)
def summarize(z,y):
    s=align(z,y)
    m,g,t=details(s)
    a,gg,_=details(ctr(s))
    good=m>0;hit=a>0
    assert np.abs(g-gg).max()<1e-9
    scores=np.stack([s[...,idx,p].sum(-1)for p in perm],-1)
    dif=scores[...,:1]-scores[...,1:]
    assert (np.abs(g-(dif/np.array([sum(idx!=p)for p in perm[1:]])).min(-1))<1e-9).all()
    p2=t[...,:6].min(-1)>0
    allgood=good.all(-1)
    return dict(n=len(g),raw=int(good.sum()),ctr=int(hit.sum()),fixed=int((hit&~good).sum()),broken=int((~hit&good).sum()),
        raw_all=int(allgood.sum()),ctr_all=int(hit.all(-1).sum()),gt=int((g>0).sum()),zero=int((g==0).sum()),
        separated=int((~allgood&(g>0)).sum()),unrecoverable=int((g<=0).sum()),
        two_ok=int(p2.sum()),two_only=int((p2&(g<=0)).sum()),near=int((abs(g)<=1e-4).sum()),
        min_gamma=float(g.min()),median_gamma=float(np.median(g)),max_gamma=float(g.max()),
        quantiles=[float(q)for q in np.quantile(g,[.05,.25,.75,.95])],raw_worst_median=float(np.median(m.min(-1))))

def assignments(z,y):
    scores=np.stack([z[:,idx,p].sum(-1)for p in perm],-1)
    top=np.argmax(scores,-1)
    out=np.array(perm)[top]
    greedy=[]
    for s in z:
        rows=list(range(4));cols=rows.copy();g=np.zeros(4,int)
        while len(rows)>1:
            v=s[np.ix_(rows,cols)]
            sorted_v=np.sort(v,axis=1)
            t=np.argmax(sorted_v[:,-1]-sorted_v[:,-2])
            j=v[t].argmax()
            g[rows.pop(t)]=cols.pop(j)
        g[rows[0]]=cols[0]
        greedy.append(g)
    pr=z.argmax(-1)
    tied=(np.diff(np.sort(scores),axis=1)[:,-1]==0)
    g=np.array(greedy)
    return dict(joint_exact=int((out==y).sum()),joint_all=int(((out==y).all(1)&~tied).sum()),
        greedy_exact=int((g==y).sum()),greedy_all=int((g==y).all(1).sum()),equal=int((out==g).all(1).sum()),
        joint_ties=int(tied.sum()),fixed_joint=int(((out==y)&(pr!=y)).sum()),broken_joint=int(((out!=y)&(pr==y)).sum()))
def archive(p):
    old=json.loads(p.read_bytes())
    check=Path(__file__).resolve().parents[1]/'TextCompose01'/'checks.py'
    assert old['hash']==hashlib.sha256(check.read_bytes()).hexdigest()
    results={}
    for label in ('ordinary','masked'):
        rows=[old[label][k]for k in ('F','F_B','F_C','F_D')]
        z=np.array([[r['values']for r in x]for x in rows]).transpose(1,0,2)
        y=np.array([[v[i]for i in p]for p,v in product(perm,perm)])
        s=align(z,y)
        m,g,co=details(s)
        # Strictly bounded difference constraints give a witness for each matrix.
        d=np.diagonal(s,axis1=-2,axis2=-1)[...,None]-s-g[:,None,None]
        d[:,idx,idx]=np.inf
        b=np.zeros((len(s),4))
        for _ in range(3):b=np.minimum(b,(d+b[:,None,:]).min(2))
        assert np.abs(details(s-b[:,None,:])[0].min(1)-g).max()<1e-9
        q=np.stack([np.array([perm.index(tuple((i+j)%4 for i in p))for j in range(4)])for p in perm if p[0]==0])
        ids=(24*q[:,None,:]+np.arange(24)[None,:,None]).reshape(-1,4)
        pcycle=summarize(z[ids].transpose(0,2,1,3).reshape(-1,4,4),y[ids].transpose(0,2,1).reshape(-1,4))
        raw_all=(m>0).all(-1)
        center_all=(details(ctr(s))[0]>0).all(-1)
        results[label]=dict(same_prefix=summarize(z,y),other_prefix_Pcycle=pcycle,assignment=assignments(z,y),
            group_ctr_gained=int((~raw_all&center_all).sum()),group_ctr_lost=int((raw_all&~center_all).sum()),
            raw_errors_in_Gamma_positive_groups=int(((m<0)&(g>0)[:,None]).sum()),
            full_hits=int(((z.argmax(2)==y)&np.array([[r['valid']for r in x]for x in rows]).T).sum()),
            by_limit_length=[int(((co[:,lo:hi].min(1))==g).sum())for lo,hi in ((0,6),(6,14),(14,20))])
        assert results[label]['assignment']['joint_all']==results[label]['same_prefix']['gt']
        if label=='ordinary':gold=g;old_ok=m>0
        else:results['paired']=dict(gamma_gt_lost=int(((gold>0)&(g<=0)).sum()),gamma_gt_gained=int(((gold<=0)&(g>0)).sum()),
            raw_lost=int((old_ok&(m<=0)).sum()),raw_gained=int((~old_ok&(m>0)).sum()))
    return results

if __name__=='__main__':
    assert __debug__
    with Path(sys.argv[2]).open('x',encoding='utf8',newline='\n')as f:print(json.dumps(archive(Path(sys.argv[1])),indent=2),file=f)
