"""CPU tests for the one-table fit and for the oracle versus autonomous execution.
Uses only small synthetic tensors, never the test set's questions or answers.
"""
import torch
from types import SimpleNamespace
import probe as p


def independent(q, k, v, mask=None, scale=.25):
    h = q.shape[1] // k.shape[1]
    w = q.float() @ k.repeat_interleave(h,1).float().transpose(-2,-1) * scale
    if mask is not None:
        w = w + mask.float()
    values = v.repeat_interleave(h,1).float()
    return (w.softmax(-1) @ values).transpose(1,2).contiguous().to(q.dtype)


def tests():
    torch.manual_seed(12)
    torch.set_num_threads(1)
    for d,h,r in ((512,1,5),(256,2,3)):
        # An actual rank-two drift in the query, and the exact centered key identity.
        a,b = torch.randn(h,d,2)*.1,torch.randn(h,d,2)*.1
        W = a @ b.transpose(1,2)
        x = torch.randn(h,24,d)
        y = x + x @ W
        k = torch.randn(h,256,d)
        kk = p.corrected(k,dict(fit=(a,b)))["fit"]
        orig = y @ k.transpose(1,2)
        new = x @ kk.transpose(1,2)
        torch.testing.assert_close(new-new.mean(-1,keepdim=True),orig-orig.mean(-1,keepdim=True),rtol=1e-5,atol=8e-5)
        # Fit on synthetic calibration only; zero drift must leave every key unchanged.
        Q = [torch.randn(h,r,(8//h)*(1+i%4),d).bfloat16() for i in range(12)]
        fits = p.fit([torch.stack([q,q]) for q in Q])
        assert all(torch.equal(u,k) for u in p.corrected(k,fits).values())
        print("identity",h,d,p.stamp(fits)[1])
    # Check the low-rank regression itself on an identifiable rank-two instance.
    h,d=2,16
    a,b = torch.randn(h,d,2)*.3, torch.randn(h,d,2)*.3
    W = a @ b.transpose(-1,-2)
    x = torch.randn(h,3,9,d)
    y = x + (x.flatten(1,2) @ W).view_as(x)
    pairs = [torch.stack([y,x]) for _ in range(12)]
    u,v = p.fit(pairs,rank=2,shrink=1.e-6)["fit"]
    ratio = (u.float()@v.float().transpose(1,2)-W).norm()/W.norm()
    assert ratio < .01
    # Conditional visual oracle keeps the sparse branch's image weight, not the donor's.
    q,donor = [torch.randn(2,8,5,16) for _ in range(2)]
    k,v = [torch.randn(2,2,26,16) for _ in range(2)]
    m=torch.zeros(2,1,5,26)
    m[...,-5:] = torch.full((5,5),-torch.inf).triu(1)
    got=p.conditional(q,donor,k,v,m,3,21,.25)
    K,V=[z.repeat_interleave(4,1) for z in (k,v)]
    w=(q@K.transpose(2,3)*.25+m).softmax(-1)
    cond=(donor@K[:,:,3:21].transpose(2,3)*.25).softmax(-1)
    w[...,3:21] = w[...,3:21].sum(-1,keepdim=True)*cond
    err = ((w@V).transpose(1,2) - got).abs().max()
    assert err < 1.e-5
    print("rank2 relative error",float(ratio),"conditional output max",float(err))


class Fake:
    """Small unpadded model stub. Exercises the same branches on free and common histories."""
    def __init__(self, page, arms):
        self.p, self.arms = page, arms
        self.runs=[]

    def forward(self,tokens,cache=None,history=0,last=1):
        self.history=history
        self.seen=[]
        ids=tokens.expand(len(self.arms),-1)
        self.runs.append(ids.clone())
        b,t=ids.shape
        hidden = self.p.embed[ids]
        carry = {}
        for i,mod in enumerate(self.p.model.mods):
            q = hidden.reshape(b,t,4,8).transpose(1,2).contiguous()
            owner=self.owner[i]
            if i==owner:
                k,v = q[:,:2].clone(),q[:,2:].clone()
                if cache is not None:
                    k,v = (torch.cat((u,z),2)for u,z in zip(cache[i],(k,v)))
                carry[i] = (k,v)
            k,v = carry[owner]
            z,_=self(mod,q,k,v,scaling=.25)
            hidden=hidden+.2*z.reshape(b,t,32)
        assert self.seen==list(range(5))
        return (hidden[:,-last:,:]@self.p.head).float(),carry


def all_branches():
    def kl(z):
        lp=z.log_softmax(-1)
        return (lp[0].exp()*(lp[0]-lp)).sum(-1).clamp_min(0)
    def sdpa(mod,q,k,v,M,**kw):
        return independent(q,k,v,M,kw["scaling"]),None
    p.e=SimpleNamespace(ORIG=sdpa,kl=kl)
    class Reader(p.Intervention,Fake):
        pass
    blocks=[(torch.randn(1,2,14,8),torch.randn(1,2,14,8)) for _ in range(3)]
    blocks += [blocks[1],blocks[2]]
    mods=[object()for _ in range(5)]
    model=SimpleNamespace(rule={"owner":[0,1,2,1,2],"sources":{"global":[0,2]}},mods=mods,
                          layers={id(m):i for i,m in enumerate(mods)},ends=[98,99],
                          answer=lambda seq: dict(ids=seq,text="",eos=False))
    pg=SimpleNamespace(suffix=torch.tensor([[0,3,1]]),blocks=blocks,n=12,end=14,idx=torch.arange(2,14),
                       model=model,embed=torch.randn(48,32),head=torch.randn(32,48))
    rows={"cal":[2,4,12],"last":[8,1,12]}
    order=list(range(11,-1,-1))
    sample,steps=Reader(pg,rows,order,{},True).calibrate()
    assert steps==4 and sample.shape==(2,2,2,8,8)
    params=p.fit([sample]*12,rank=3)
    tables=p.corrected(blocks[2][0][0,:,2:],params)
    ctl=Reader(pg,rows,order,tables)
    answers, first=ctl.free()
    for h in ctl.runs:
        for guide,candidate in p.GUIDES.items():
            assert torch.equal(h[p.ARMS.index(guide)],h[p.ARMS.index(candidate)])
    diag=ctl.forced(answers)
    assert len(diag["readers"])==2 and diag["steps"]==4
    assert set(answers)==set(p.REPORT)
    changed=Reader(pg,rows,order,tables)
    for guide in p.GUIDES:
        changed.shared_keys[p.ARMS.index(guide)].mul_(10)
    altered=changed.forward(pg.suffix)[0][:,0]
    assert all(torch.equal(altered[p.ARMS.index(k)],first[p.ARMS.index(k)]) for k in p.DRIFT)
    assert any(not torch.equal(altered[p.ARMS.index(g)],first[p.ARMS.index(g)]) for g in p.GUIDES)
    print("PASS calibration, 14 branches, 24-step independent histories, teacher control and guide isolation")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    tests()
    all_branches()
