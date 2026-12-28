"""Offline only. Verify the KL identity on synthetic logits, then re-analyze the
last pair of the archived Qwen2.5-VL cube, without assuming access to raw logits.
Run with python -B audit_tail.py. All results go to stdout.
"""
from pathlib import Path
from hashlib import sha256
import json, itertools, sys, math
import numpy as np

D=Path(__file__).resolve().parent
P=D.parent/'R4'/'scores'/'CubeD.json'
SEED=1228
def lse(z):
    m=z.max(axis=-1,keepdims=True)
    return m+np.log(np.exp(z-m).sum(-1,keepdims=True))
def verify():
    # Curvature = log density-ratio overlap. The probabilities share a common support.
    rng=np.random.default_rng(SEED)
    a,b,c,d,t,u=rng.normal(size=(6,500,27))
    def p(z):return np.exp(z-lse(z))
    def L(z,t):return (p(t)*((t-lse(t))-(z-lse(z)))).sum(-1)
    zstar=b+c-a
    ratio=np.log((p(b)*p(c)/p(a)).sum(-1))
    for teacher in [t,u,a]:
        curve=L(zstar,teacher)-L(b,teacher)-L(c,teacher)+L(a,teacher)
        np.testing.assert_allclose(curve,ratio,atol=2e-12)
    align=((p(b)-p(a))*(p(c)-p(a))/p(a)).sum(-1)
    np.testing.assert_allclose(np.expm1(ratio),align,atol=2e-12)
    # Addition of two identical logit perturbations yields C>0 even when logits add.
    a=np.zeros((1,2));b=c=np.array([[1.,-1.]])
    assert float(np.log((p(b)*p(c)/p(a)).sum()))>0
    # Standard pre-norm additive residual identity at a fixed token pair.
    def delta(v):return v[1]+v[2]-v[3]-v[0]
    att,mlp=rng.normal(size=(2,4,8,32))
    h=rng.normal(size=32)+(att+mlp).sum(1)
    g=rng.normal(size=32)
    inv=1/np.sqrt(np.square(h).mean(1)+1e-6)
    lhs=delta((h@g)*inv)
    rhs=delta((h@g)*(inv-inv[0]))+inv[0]*(delta(att@g)+delta(mlp@g)).sum()
    np.testing.assert_allclose(lhs,rhs,atol=2e-12)
    # Effective sample size and matrix rank need not agree.
    X=np.array([[1.],[-1.],[1.],[-1.]])
    A=np.tile(np.array([.26,.24,.26,.24]),(7,1))
    assert np.linalg.matrix_rank(A@X)==1 and 1/(A[0]@A[0])>3.99

def audit():
    raw=json.loads(P.read_text(encoding='utf8'))
    assert raw['env']['script']==sha256((P.parents[1]/'cube.py').read_bytes()).hexdigest()
    d=raw['items']
    order=json.loads((D.parent/'结果'/'D1.json').read_text(encoding='utf8'))['files']
    assert [a['page'] for a in d]==[a['id'] for a in order]
    n=len(d)
    assert n==len(set(q['page'] for q in d))==32
    assert all(q['history_match'] for q in d)
    fs=[(i,j,s) for i,j in itertools.combinations(range(7),2) for s in range(128)
        if not ((s>>i)&1 or (s>>j)&1)]
    assert len(fs)==672 and fs[-32:]==[(5,6,s) for s in range(32)]
    faces=np.asarray([v['faces'] for v in d],dtype=float)
    assert faces.shape==(32,672,5)
    total,fwd,curv,var,offset=np.moveaxis(faces[:,-32:],2,0)
    def get(k):
        a=np.asarray([v['tables'][k][0] for v in d],dtype=float)
        assert a.shape==(32,128)
        return np.split(a,4,axis=1)
    def mixed(v):
        z,a,b,c=v
        return z+c-a-b
    np.testing.assert_allclose(mixed(get('kl')),total,atol=3e-6)
    np.testing.assert_allclose(fwd+curv,total,atol=3e-6)
    np.testing.assert_allclose(mixed(get('kl_high'))+offset,total,atol=3e-6)
    z,a,b,c=get('teacher_pair')
    margin=-mixed((z,a,b,c))
    rows=dict(interaction=total,forward=fwd,curvature=curv,forward_minus_curvature=fwd-curv,
              fixed_pair_loss=margin,first_top1_loss=-mixed(get('agree')),
              high_teacher=mixed(get('kl_high')),centered_nonadditive_energy=var,
              A_alone=z-a,B_alone=z-b)
    ids=np.random.default_rng(SEED).integers(0,n,size=(10000,n))
    def summarize(q):
        # first average across backgrounds for each page, never resample backgrounds
        w=q.mean(1);ci=np.quantile(w[ids].mean(1),[.025,.975])
        return [round(float(u),6) for u in (w.mean(),*ci,np.median(w),np.sort(w)[:-1].mean())]
    print('python numpy',sys.version.split()[0],np.__version__)
    print('source',sha256(P.read_bytes()).hexdigest())
    print('columns: page mean; paired percentile endpoints; median; largest-page-removed mean')
    for k,y in rows.items():print(k,summarize(y),'high_context',summarize(y[:,:1]))
    print('F*C<0 over page x bg',int((fwd*curv<0).sum()))
    print('F*C<0 over bg after page means',int((fwd.mean(0)*curv.mean(0)<0).sum()))
    print('F*C<0 all faces after page means',int((faces[:,:,1].mean(0)*faces[:,:,2].mean(0)<0).sum()))
    print('C positive and negative',int((curv>1e-5).sum()),int((curv<-1e-5).sum()))
    print('single deficits both positive',int(((z>a)&(z>b)).sum()))
    print('Delta positive, C negative',int(((total>0)&(curv<0)).sum()))
    print('abs max C',float(np.abs(curv).max()))
    print('curvature and forward ranges over background means',
          [(round(q.mean(0).min(),5),round(q.mean(0).max(),5)) for q in (curv,fwd)])
    # All-high background only. z1 was computed from single-block logits.
    # The archived z1 loss for the pair is not the observed two-block loss.
    pairs=list(itertools.combinations(range(7),2))
    for depth in (1,4):
        def step_mean(t):
            return np.array([np.array(a['tables'][t])[:depth].mean(0) for a in d])
        base=step_mean('kl')
        additive=step_mean('z1')
        def interaction(arms):
            return np.array([arms[:,(1<<i)|(1<<j)]-base[:,1<<i]-base[:,1<<j]+base[:,0]
                             for i,j in pairs]).T
        C=interaction(additive)
        Y=interaction(base)
        if depth==1:
            np.testing.assert_allclose(C[:,-1],curv[:,0],atol=3e-6)
            np.testing.assert_allclose(Y[:,-1],total[:,0],atol=3e-6)
        for count in (12,32):
            r=C[:count].mean(0);w=Y[:count].mean(0)
            print('prefix depth / pages',depth,count,'tail rank by C',1+int((r>r[-1]).sum()),
                  'best C',pairs[r.argmax()],'best observed',pairs[w.argmax()])
            print('tail (C,observed,forward)',r[-1],w[-1],w[-1]-r[-1],
                  'best C pair (C,observed)',r.max(),w[r.argmax()])
if __name__=='__main__':
    verify();audit()

