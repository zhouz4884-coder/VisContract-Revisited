"""Offline 4-bit-to-2-bit diagnostic and synthetic controls only, never run a model.
python -B probe.py
"""
from balance_v import effective_values,objective,balance_v
from round_v import round_v
import csv,json,hashlib,math,sys
from pathlib import Path
import torch
torch.set_num_threads(4)
D=Path(__file__).resolve().parent
R=D.parents[1]
P=R/'VisContract_P14_2/results/p213/capture83_v2/readout'
HASH=json.loads((R/'旧课题再选题/机会验证/readout/sources.json').read_text(encoding='utf8'))['83']['files']
def read(f):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==HASH[f.name]
    return torch.load(f,map_location='cpu',weights_only=True)

def fit(x):
    """Independent affine-fit control. Not the parent solver."""
    x=x.float()
    lo=x.amin(-1);hi=x.amax(-1);mu=x.mean(-1)
    def code(a,b):
        return ((x-a[...,None])/b[...,None].clamp_min(1.e-9)).round().clamp(0,3).byte()
    def loss(u,m):
        return (effective_values(u,m)-x).square().sum(-1)
    z=code(lo,(hi-lo)/3)
    m=torch.stack([lo,(hi-lo)/3],-1).half().unsqueeze(-2)
    default=z,m
    e=loss(z,m)
    for shrink in (1,.78,.55):
        p=code(mu+shrink*(lo-mu),shrink*(hi-lo)/3)
        for _ in range(4):
            pp=p.float()
            pc=pp-pp.mean(-1,True)
            step=((x*pc).sum(-1)/pc.square().sum(-1).clamp_min(1.e-9)).clamp_min(0)
            offset=mu-step*pp.mean(-1)
            m1=torch.stack([offset,step],-1).half().unsqueeze(-2)
            p=code(m1[...,0,0].float(),m1[...,0,1].float())
            e1=loss(p,m1);take=e1<e
            e=torch.where(take,e1,e)
            z=torch.where(take[...,None],p,z)
            m=torch.where(take[...,None,None],m1,m)
    return default,(z,m)

def pack(z):
    q=z.reshape(*z.shape[:-1],-1,4)
    return q[...,0]|(q[...,1]<<2)|(q[...,2]<<4)|(q[...,3]<<6)
def unpack(z):
    return torch.stack([((z>>i)&3) for i in [0,2,4,6]],-1).flatten(-2)
def verify():
    torch.manual_seed(5)
    for n in [1,5,19,129,320,751]:
        x=torch.randn(4,n,128).to(torch.bfloat16)
        x[0,0]=3.
        old,(u,m)=fit(x)
        for g in (1.,1/16,1/64):
            z=balance_v(x,u,m,g)
            assert z.shape==u.shape and torch.equal(z,unpack(pack(z)))
            assert torch.equal(z,balance_v(x,u,m,g))
            e=effective_values(z,m)-x.float()
            assert (objective(e,g)<=objective(effective_values(u,m)-x.float(),g)).all()
            if g==1.:assert torch.equal(z,u)
    # Exact attention readout risk of an exchangeable m-subset.
    from itertools import combinations
    e=torch.randn((1,6,4),dtype=torch.float64)
    for count in [1,2,4,6]:
        exact=torch.stack([e[:,list(t)].mean(1).square() for t in combinations(range(6),count)]).mean(0)
        torch.testing.assert_close(exact,objective(e,(6/count-1)/5))
    # Counterexample. Every row is close to value zero, except one near .5.
    x=torch.tensor([[[.48],[.34],[.32],[.30]]]).to(torch.bfloat16)
    u=torch.zeros_like(x,dtype=torch.uint8)
    m=torch.tensor([0.,1.]).half().view(1,1,1,2).expand(1,4,1,2)
    z=balance_v(x,u,m,1/16)
    y=effective_values(z,m)
    assert z[0,0,0]==1 and z.sum()==1
    assert (x.float()-y).mean().abs()<x.float().mean().abs()
    assert abs(y[0,0,0]-x[0,0,0])>abs(x[0,0,0])

def probe():
    rows=[]
    for l in range(7):
        r=[read(P/f't2_s{s}_l{l}.pt') for s in (0,32)]
        assert all(t['bits']==4 for t in r)
        w=read(P/f'wo_l{l}.pt').double()
        x=r[0]['visual_v'][0].float()
        assert torch.equal(x,r[1]['visual_v'][0].float())
        minmax,(u,m)=fit(x)
        methods={'minmax':minmax,'affine':(u,m)}
        for d in (16,64):
            methods['balance'+str(d)]=(balance_v(x,u,m,1/d),m)
            um,mm=minmax
            methods['minbal'+str(d)]=(balance_v(x,um,mm,1/d),mm)
        for seed in range(4):
            randomized=round_v(x,um,mm,seed=991+seed+l*79,mode='random')
            gated=round_v(x,um,mm,seed=991+seed+l*79,mode='gate')
            assert torch.equal(gated,um) or torch.equal(gated,randomized)
            assert torch.equal(gated,round_v(x,um,mm,seed=991+seed+l*79,mode='gate'))
            methods['random'+str(seed)]=(randomized,mm)
            methods['gate'+str(seed)]=(gated,mm)
        errs={k:effective_values(a,b)-x for k,(a,b) in methods.items()}
        for k,(a,b) in methods.items():
            assert torch.equal(a,unpack(pack(a)))
            assert len(pack(a).shape)==3
            assert pack(a).numel()+b.numel()*2==4*x.shape[1]*36
        for t in r:
            q=t['q'].reshape(4,7,128).double()/math.sqrt(128)
            scores=q@t['visual_k'][0].double().mT
            text=q@t['text_k'][0].double().mT
            mask=torch.zeros(4,x.shape[1],dtype=torch.bool).scatter_(1,t['support'][0].long(),True)
            top=torch.zeros_like(mask).scatter_(1,scores.softmax(-1).mean(1).topk(mask.sum(1)[0].item(),dim=1).indices,True)
            for regime,visible in [('full',torch.ones_like(mask)),('frozen',mask),('query_subset',top)]:
                vis=scores.masked_fill(~visible[:,None],-torch.inf)
                a=torch.cat([vis,text],2).softmax(-1)[:,:,:x.shape[1]]
                conditional=vis.softmax(-1)
                eff=conditional.square().sum(2).mean().item()
                for nm,err in errs.items():
                    d=a@err.double()
                    proj=w@d.flatten()
                    mass=err.mean(1)
                    rows.append(dict(layer=l,step=t['step'],support=regime,name=nm,
                        concentration=eff,changed_vs_affine=int((methods[nm][0]!=u).sum()),
                        changed_vs_minmax=int((methods[nm][0]!=um).sum()),numel=x.numel(),
                        mse=float(err.square().mean()),common=float(mass.square().mean()),
                        independent_term=float((a.square()@err.double().square().sum(2,True)).sum()),
                        pre=float(d.square().sum()),post=float(proj.square().sum())))
        print(l,flush=True)
    with open(D/'proxy.csv','w',encoding='utf8',newline='') as f:
        o=csv.DictWriter(f,fieldnames=rows[0].keys())
        o.writeheader();o.writerows(rows)
    print(sys.version,torch.__version__)
if __name__=='__main__':
    verify()
    probe()

