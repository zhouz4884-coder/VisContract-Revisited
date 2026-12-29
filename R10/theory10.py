"""Teacher-only T1--T3. All counterfactuals condition on the same post-RoPE q, original prefixes and mask."""
from exec10 import *
def fmt(t):return t.detach().double()
def exact(z,zh):
    a,b=fmt(z),fmt(zh)
    lp=a.log_softmax(-1);p=lp.exp()
    delta=b.logsumexp(-1)-a.logsumexp(-1);x=b-a
    mu=(p*x).sum(-1);var=(p*(x-mu.unsqueeze(-1)).square()).sum(-1)
    j=(p*(lp-b.log_softmax(-1))).sum(-1)
    assert (j>=-1.e-8).all()and (delta-mu-j).abs().max()<1.e-8
    return delta,mu,j,var
def roots(z,bf,ip):
    # convex LSE. Locate minimum and bisect both monotonic segments, including endpoints.
    a=fmt(z);w=fmt(ip)-a;ref=fmt(bf).logsumexp(-1)
    def f(t,der=False):
        v=a+t[...,None]*w
        if der:return (v.softmax(-1)*w).sum(-1)
        return v.logsumexp(-1)-ref
    one=torch.ones_like(ref);zero=torch.zeros_like(ref)
    x,y=zero,one
    for j in range(32):
        m=(x+y)*.5;b=f(m,True)>0;x,y=torch.where(b,x,m),torch.where(b,m,y)
    s=(x+y)*.5;lo=f(s);f0=f(zero);f1=f(one)
    first=(f0>=0)&(lo<=0);second=(f1>=0)&(lo<=0)
    l,r=torch.where(first,zero,s),torch.where(first,s,one)
    for j in range(32):
        m=(l+r)*.5;b=(f(m)>0)==first
        l,r=torch.where(b,m,l),torch.where(b,r,m)
    t=(l+r)*.5;has=first|second
    closest=torch.where(f0.abs()<f1.abs(),zero,one)
    t=torch.where(has,t,torch.where(lo>0,s,closest))
    return t,has,first.to(torch.int)+second.to(torch.int),f(t),lo
def geom(p,sh,s,b,q):
    st=sh.prepared.get((s,0))
    if st is None:st=prep(p.full[s][0][:,:,p.s:],s,0);sh.prepared[s,0]=st
    idx,u,ls,norm,ip,n0,tiny=fields(st,s,0,b)
    mu,x,_=st
    rr=rot(q.size(-1),s,0,q.device)
    x=x[0];u=u[0];xf=q@rr
    beta=(u*x).sum(-1,keepdim=True)/x.square().sum(-1,keepdim=True).clamp_min(1.e-30)
    xp=xf@x.transpose(-1,-2)
    yp=xf@(u-x*beta).transpose(-1,-2)
    center=q@mu[0].float().transpose(-1,-2)
    direction=xf@u.transpose(-1,-2)
    return SimpleNamespace(mu=mu,x=x,u=u,ls=ls,norm=norm,ip=ip,beta=beta.transpose(-1,-2),xp=xp,yp=yp,center=center,direction=direction,rr=rr)
def true_root(p,s,g,q,t):
    # Matched per-query FP16 stored gains, BF16 decode; diagnostic only.
    out=[]
    for i in range(len(q)):
        rows=[]
        for j in range(0,q.size(1),4):
            a=t[i,j:j+4,None,None]
            w=((1-a)*g.ls[0,i]+a*g.ip[0,i]).half()
            y=((g.u[i][None]*w.float())@g.rr.T+g.mu[0,i].float()).to(DT).float()
            z=torch.bmm(q[i,j:j+4,None],y.transpose(1,2))[:,0]
            rows.append(z.double().logsumexp(-1))
        out.append(torch.cat(rows))
    return torch.stack(out)
def measure(p,sh,cap,layouts,T,turn,grid=False,do_root=True):
    m=p.model;rr=m.rule['full'];N=p.N
    st=[];lam={a:[]for a in layouts};rtn=sh.codec=='rtn'
    for r in rr:
        s=m.rule['owner'][r];a=group_fields(p,cap[r],s,T)
        Z=a.z.double();lp=Z.log_softmax(-1);prob=lp.exp();h=(prob*(lp+math.log(N))).sum(-1)/math.log(N)
        t=torch.arange(a.L,device=Z.device)[None].expand(a.h*a.g,-1).reshape(h.shape);heads=torch.arange(a.h*a.g,device=Z.device).repeat_interleave(a.L).reshape(h.shape)
        meta={k:t*0+v for k,v in dict(turn=turn,reader=r,source=s).items()}
        meta.update(head=heads,pos=t,h=h,alpha=a.alpha,A=a.A,T=a.T)
        for b in sorted(set(v[s][0]for v in layouts.values())):
            matched=[n for n,v in layouts.items()if v[s][0]==b]
            forname='RTN'if rtn else 'LS'
            def calc(method):
                k=sh.col(s,0,b,method)[0,:,p.s:].float()
                return (a.q@k.transpose(-2,-1)).double()
            rotated=not rtn
            zls=calc(forname)
            dct=dict(meta,bit=t*0+b)
            if rotated:
                g=geom(p,sh,s,b,a.q)
                if do_root:
                    z0=g.center+g.direction*g.ls[0].transpose(1,2);z1=g.center+g.direction*g.ip[0].transpose(1,2)
                    zbf=g.center+g.xp
                    root,exists,nroots,res,low=roots(z0,zbf,z1)
                    empirical=true_root(p,s,g,a.q,root)-Z.logsumexp(-1)
                    dct.update(root=root,root_ok=exists,nroots=nroots,root_res=res,root_real=empirical,phi_min=low)
                if grid:
                    u=[]
                    for k in range(9):
                        z=calc('L'+str(k))
                        u.append(float((z.logsumexp(-1)-Z.logsumexp(-1)).square().mean()))
                    for nam in matched:lam[nam].append(u)
            for method in (['RTN']if rtn else ['LS','NORM','IP','CONST12']):
                z=zls if method==forname else calc(method)
                delta,mu,j,var=exact(Z,z)
                row=dict(dct,delta=delta,mu=mu,gap=j,var=var,d2=mu+.5*var,rem=delta-mu-.5*var,
                         delta_ls=z.logsumexp(-1)-zls.logsumexp(-1),qmass=(z.logsumexp(-1)-a.T).sigmoid())
                if rotated:
                    stored,ideal=choose(g.ls,g.norm,g.ip,method,b,a.d)
                    gh=ideal[0].transpose(1,2);beta=g.beta
                    gam=(gh*beta).double()
                    sv=(gam-1)*g.xp.double();ov=(gh*g.yp).double()
                    S=(prob*sv).sum(-1);O=(prob*ov).sum(-1)
                    pv=(prob*(z-Z-sv-ov)).sum(-1)
                    assert (S+O+pv+j-delta).abs().max()<1.e-8
                    xbar=(prob*g.xp).sum(-1);ybar=(prob*gam).sum(-1)
                    row.update(S=S,O=O,rest=pv,xbar=xbar,uniform=g.xp.mean(-1),gamma=ybar,cov=S-(ybar-1)*xbar,
                        stored_gamma=(prob*(stored.float()[0].transpose(1,2)*beta)).sum(-1))
                names=list(row);u=torch.stack([row[k].double()for k in names],-1).reshape(-1,len(names)).cpu().numpy().tolist()
                for nam in matched:
                    st.extend(dict(arm=nam,rule=method,**dict(zip(names,v)))for v in u)
    return st,{k:np.mean(v,axis=0).tolist()for k,v in lam.items()if v}
def calibrate(m,d):
    tag=m.tag;spec=W['spec'][tag];L={b:v['J']for b,v in spec['initial'].items()}
    qstore=[];errors=[];med=[]
    for j in range(12):
        t=clock();p=get(m,j,True);x,T=teacher(p)
        assert T==spec['cal'][j]['T']
        z,cap=watch(p,x,T);z0=ready(rows(p,[(p.start,p.full)]),x,T)[0];assert torch.equal(z,z0)
        sh=Shelf(p);records,ls=measure(p,sh,cap,L,T,0,True)
        raw=savecal(p,x,T,z,cap,d,j)
        write(d/f'i{j:04d}.json',dict(j=j,src=p.src,idx=p.idx,N=p.N,s=p.s,T=T,history=key(x),tensor=raw,metrics=records,grid=ls,
                  columns=sh.columns,sec=clock()-t,peak=torch.cuda.max_memory_allocated()))
        qstore.extend(v['h']for v in records if v['bit']==1 and v['rule']=='LS' and v['arm']=='1.25')
        errors.append(ls);print(j,p.N,T,round(clock()-t,2),flush=True)
        del p,sh,z,cap,z0
    g={b:np.mean([v[b]for v in errors],0).tolist()for b in L}
    cuts={}
    for b in L:
        pts=[v['h'] for j in range(12)for v in rd(d/f'i{j:04d}.json')['metrics']if v['bit']==1 and v['rule']=='LS' and v['arm']==b]
        cuts[b]=np.quantile(pts,[1./3,2./3]).tolist() if pts else []
    write(d/'cal.lock.json',dict(utc=time.time(),tag=tag,losses=g,choice={b:int(np.argmin(g[b]))for b in g},cuts=cuts,formula='high sharpness -> smaller LS delta and lower IP positive fraction',
            digests={k.name:digest(k)for k in d.glob('*.json')},protocol=digest('protocol.lock.json')))
@torch.no_grad()
def run(job,tag):
    torch.backends.cuda.matmul.allow_tf32=False
    d=Path(job);d.mkdir();m=make_model(tag);write(d/'env.json',stamp(m))
    calibrate(m,d)
    print('completed',tag)
if __name__=='__main__':run(*sys.argv[1:])