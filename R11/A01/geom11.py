"""Teacher-forced token-only geometry. No labels. CAL uses held-out table for its own page."""
from cal11 import *
from fit11 import config,utc
from base10 import safe
import layout11 as L,math
from collections import defaultdict
def lse(z):return z.logsumexp(-1)
def klber(a,b):
    return a.sigmoid()*(torch.nn.functional.softplus(-b)-torch.nn.functional.softplus(-a))+(-a).sigmoid()*(torch.nn.functional.softplus(b)-torch.nn.functional.softplus(a))
def norm(x):return x.square().sum(-1)
def tr(x):return x.transpose(-1,-2)
def theta(x,y):return ((x*y).sum(-1)/(norm(x)*norm(y)).sqrt().clamp_min(1.e-30)).clamp(-1,1)
def zangle(z1,z2):return theta(z1,z2)
def field(shape,value):return torch.full(shape,float(value),device='cuda',dtype=torch.float64)
def geom_fields(p,cap,r,T):
    owner=p.model.rule['owner'][r]
    g=x.group_fields(p,cap[r],owner,T)
    K,V=p.full[owner];q,k,v=cap[r];Lq=k.size(2)
    tk=torch.cat((K[:,:,:p.s],k),2)[0].float()
    tv=torch.cat((V[:,:,:p.s],v),2)[0].double()
    tx=g.q@tr(tk)
    tx[...,p.s:]+=torch.full((T,Lq),-torch.inf,device='cuda').triu_(1+Lq-T).repeat(g.g,1)
    z=g.z.double();assert torch.isfinite(z).all()
    A=lse(z);l=tx.double();tl=lse(l)
    assert torch.isfinite(tl).all()
    t=l.softmax(-1)@tv;mv=z.softmax(-1)@g.V.double()
    u=(A-tl).sigmoid()[...,None]*(mv-t)
    return SimpleNamespace(q=g.q,K=g.K,V=g.V,m=mv,t=t,u=u,h=g.h,d=g.d,g=g.g,T=T,z=z,A=A,a=(A-tl).sigmoid(),raw=A-tl,tz=tx,
           prob=z.softmax(-1),logp=z.log_softmax(-1),energy=norm(t+u),tm=norm(mv-t),sharp=(z.softmax(-1)*(z.log_softmax(-1)+math.log(p.N))).sum(-1)/math.log(p.N),tl=tl)
def projection(g,mhat,logit,delta,ideal,baseg=None):
    d=mhat-g.t;d2=norm(d)
    dot=(g.u*d).sum(-1)
    astar=torch.where(d2==0,0.,dot/d2.clamp_min(1.e-300)).clamp(0,1)
    def err(a):return norm(g.u-a[...,None]*d)
    u0=logit.sigmoid()
    uc=(logit+delta).sigmoid();star=err(astar);ec=err(uc);e0=err(u0)
    identity=d2*(uc-astar).square()+2*(uc-astar)*(astar*d2-dot)
    return dict(E0=e0,EC=ec,E_star=star,rec=e0-ec,space=ec-star,astar=astar,actual_corrected=uc,
        endpoints=((astar<=0)|(astar>=1)).double(),degenerate=(d2==0).double(),optgap=(astar-g.a).abs(),
        identity=(ec-star-identity).abs(),Ealpha=err(g.a),alpha_cost=err(g.a)-star,Eideal=err((logit+ideal).sigmoid()),
        m_cos=zangle(g.m,mhat),direction_cos=zangle(g.m-g.t,d),direction_delta=norm(mhat-g.m),delta_norm=norm(d))
def parts(p,sh,s,bit,mode,g,K,z):
    # Input to the encoder, not a readout of the decoded row.
    st=sh.prepared[s,0];mu,v,_=st
    idx,u,ls,no,ip,n0,tiny=c.fields(st,s,0,bit)
    gh,ideal=c.choose(ls,no,ip,mode,bit,g.d)
    v=v[0];u=u[0];q=g.q@c.rot(g.d,s,0,g.q.device)
    ratio=(v*u).sum(-1,keepdim=True)/norm(v).unsqueeze(-1).clamp_min(1.e-30)
    proj=q@tr(v);frac=tr(ratio*ideal[0]);eta=(q@tr(u-v*ratio))*tr(ideal[0])
    S=((frac-1).double()*proj*g.prob).sum(-1)
    O=(eta*g.prob).sum(-1)
    residual=(g.prob*((z-g.z)-(frac-1).double()*proj-eta)).sum(-1)
    return dict(S=S,O=O,finite=residual,stored_gamma=(tr(gh[0].float()*ratio)*g.prob).sum(-1))
def rules(mode,b):
    if mode in ('IP','IP1')and(mode=='IP'or b==1):return 'IP'
    if mode in ('CONST12','CONST1')and (mode=='CONST12'or b==1):return 'CONST12'if b<=2 else'LS'
    return 'LS'
def offsets(fold,r,g,b):
    return torch.tensor(fold['C'][str(r)],device='cuda',dtype=torch.float32)[:,None].expand_as(g.a).double() if b==1 else torch.zeros_like(g.a)
def arow(g,alpha,mhat):
    return norm(g.u-alpha.unsqueeze(-1)*(mhat-g.t)).mean()
def assemble(p,cap,T,sh,pl,fit,j,turn,dest,cal=True,targets=None):
    fold=fit['loo'][j]if cal else fit['all'];grid=pl['layouts'];rot=sh.codec=='rot'
    hh=defaultdict(dict);power=[];atoms=[];keys=[];sources=[];bundle={};idxs={};hmap={};control=[]
    def add(n,g):hh[n][g]=[]
    for n,v in grid.items():
        for name in pl['reads'][n]:add(n,name)
    if rot:
        for n in ['12','21']:
            for name in ('00','10','01','11'):add(n,'mix'+name)
    ncheck=[];full_s=torch.tensor(0.,dtype=torch.float64,device='cuda')
    risksum=defaultdict(dict)
    for s in pl['glob']:full_s+=norm(p.full[s][0][:,:,p.s:].double()).sum()
    for r in p.model.rule['full']:
        s=p.model.rule['owner'][r]
        assert s in pl['glob']
        g=geom_fields(p,cap,r,T);power.append(g.energy.mean())
        assert g.q.size(1)==g.g*T
        sat=((g.a<=.01)|(g.a>=.99)).double()
        consts=dict(sharpness=g.sharp,alpha=g.a,ell=g.raw,m_minus_t=g.tm.sqrt(),saturated=sat,bf_energy=g.energy)
        zmemo={};vmemo={};book={}
        atoms_for={}
        def visual(b,method):
            if (b,method)in zmemo:return zmemo[b,method]
            kval=sh.col(s,0,b,method)[0,:,p.s:].float()
            z32=g.q@tr(kval)
            z=z32.double();A=lse(z)
            e=z-g.z;mu=(g.prob*e).sum(-1)
            pk=z.log_softmax(-1)
            kl=(g.prob*(g.logp-pk)).sum(-1)
            dv=A-g.A
            prob=pk.exp()
            raw=A-g.tl
            kvalE=norm((kval-g.K).double()).sum()
            meta=dict(delta_vis=dv,mean_e=mu,KL_in=kl,alpha_hat=raw.sigmoid(),
                variance_e=(g.prob*(e-mu[...,None]).square()).sum(-1),delta_ber=klber(g.raw,raw),
                ratio_mse=field(g.a.shape,0)+kvalE/full_s)
            ncheck.append((dv-mu-kl).abs().max())
            if rot:
                meta.update(parts(p,sh,s,b,method,g,kval,z))
                ncheck.append((dv-meta['S']-meta['O']-meta['finite']-kl).abs().max())
            if cal and b<=2:
                bundle[f'R{r}_K{b}_{method}']=z32.detach().cpu().numpy()
            zmemo[b,method]=raw,prob,kvalE,meta,z32
            return zmemo[b,method]
        if cal:
            bundle[f'R{r}_BF']=g.z.float().cpu().numpy();bundle[f'R{r}_text']=g.tz.cpu().numpy()
            bundle[f'R{r}_query']=g.q.cpu().numpy()
            bundle[f'R{r}_V']=g.V.cpu().numpy()
        for n,v in grid.items():
            bk,bv=v[s]
            for name in pl['reads'][n]:
                method=rules(name,bk)
                shift=name if name in ('C','AVG1','-C','ORACLE')and bk==1 else '0'
                sig=bk,bv,method,shift
                if sig not in book:
                    z,prob,kmse,meta,z32=visual(bk,method)
                    if bv not in vmemo:vmemo[bv]=sh.col(s,1,bv,'LS')[0,:,p.s:].double()
                    mh=prob@vmemo[bv]
                    ideal=offsets(fold,r,g,bk)
                    if shift=='AVG1':actual=field(g.a.shape,fold['AVG1'])
                    elif shift=='ORACLE':actual=g.raw-z
                    elif shift=='-C':actual=-ideal
                    elif shift=='C':actual=ideal
                    else:actual=torch.zeros_like(ideal)
                    eff=actual.bfloat16().double()
                    ev=projection(g,mh,z,ideal.bfloat16().double(),ideal)
                    ncheck.append(ev['identity'].max())
                    a=(z+eff).sigmoid()
                    evalue=arow(g,a,mh)
                    # Score-shift path compared against an unsplit softmax at explicit FP32 on identical inputs.
                    y32=torch.cat((z32+eff.float().unsqueeze(-1),g.tz),-1)
                    tvec=torch.cat((p.full[s][1][:,:,:p.s],cap[r][2]),2)[0].float()
                    vv=torch.cat((vmemo[bv].float(),tvec),1)
                    y=y32.softmax(-1)@vv
                    yideal=g.t+a.unsqueeze(-1)*(mh-g.t)
                    mmerr=norm(y.double()-yideal)
                    rotterm=dict(meta)
                    zero=torch.zeros_like(z)
                    detail={**consts,**rotterm,**ev,'delta_text':zero,'delta_net':z-g.raw+eff,
                           'read_delta_vis':z-g.raw+eff,'alpha_read':a,'shift_requested':actual,'shift_applied':eff,
                           'rounding':(actual-eff).abs(),'E_read':norm(g.u-a[...,None]*(mh-g.t)),
                           'E32':norm(y.double()-g.t-g.u),'output32_error':mmerr.sqrt(),'p_read_kl':klber(g.raw,z+eff),
                           'alpha_delta':a-g.a,'p_E':(a-g.a).square()*g.tm,
                           'm_effect':norm(mh-g.m)*g.a.square(),'m_norm':norm(mh).sqrt()}
                    detail.update(delta_vis_raw=meta['delta_vis'],delta_vis=meta['delta_vis']+eff,mean_e_raw=meta['mean_e'],mean_e=meta['mean_e']+eff,
                           alpha_hat=a,alpha_hat_raw=meta['alpha_hat'],headroom_alpha=norm(g.u-g.a[...,None]*(mh-g.t))-ev['E_star'])
                    names=list(detail)
                    arr=torch.stack([detail[field].expand_as(g.a).double()for field in names],-1).view(g.h*g.g,T,len(names))
                    if not keys:keys=names
                    assert keys==names
                    atom=len(atoms)
                    atoms.append(arr);sources.append([r,s,bk,bv,method,shift])
                    flat=torch.stack([evalue,ev['E_star'].mean(),kmse/full_s/p.model.rule['owner'].count(s),
                        ((a-g.a)**2).mean(),((a-g.a)**2*g.tm).mean(),klber(g.raw,z+eff).mean(),meta['KL_in'].mean()])
                    book[sig]=(atom,flat,a,mh)
                atom,flat,a,mh=book[sig]
                if targets and n in targets and s in targets[n] and name in ['0','C']:
                    _,prob,_,_,_=visual(bk,method)
                    refV=prob@g.V.double();refK=g.prob@vmemo[bv]
                    control.append(dict(layout=n,reader=r,mode=name,values=torch.stack([arow(g,g.a,refK),arow(g,a,refV),arow(g,g.a,g.m),flat[0]])))
                hh[n][name].append(flat)
                idxs.setdefault(n,{}).setdefault(name,[]).append(atom)
                if n in ('12','21')and name in ('0','IP'):atoms_for[n,name]=(a,mh)
        if rot:
            for n in ['12','21']:
                for i in '01':
                    for k in '01':
                        a=atoms_for[n,('0','IP')[int(i)]][0];mh=atoms_for[n,('0','IP')[int(k)]][1]
                        hh[n]['mix'+i+k].append(arow(g,a,mh))
    denom=torch.stack(power).mean()
    err=float(torch.stack(ncheck).max())
    assert err<1.e-8,err
    metrics=['E','E_star','mse','mass','alpha','ber','in_kl']
    out={};hy={}
    for n,ms in hh.items():
        out[n]={}
        for name,v in ms.items():
            val=torch.stack(v).mean(0)
            if name.startswith('mix'):hy.setdefault(n,{})[name[3:]]=float(val)
            else:
                z=val.tolist();z[2]*=len(v)
                out[n][name]=dict(zip(metrics,z))
    a=torch.stack(atoms).cpu().numpy()
    assert np.isfinite(a).all()
    # Exact reconstruction of every per-layout / per-reader record via the atom index.
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    by=dest.with_suffix('.npz')
    with by.open('xb')as f:np.savez_compressed(f,a=a)
    if cal:
        raw=dest.with_suffix('.teacher.npz')
        with raw.open('xb')as f:np.savez(f,**bundle)
    for item in control:item['values']=item['values'].tolist()
    return dict(j=j,turn=turn,model=p.model.tag,codec=sh.codec,N=p.N,s=p.s,rope_delta=p.delta,src=p.src,T=T,heads=g.h*g.g,kv_heads=g.h,
        risk=out,denom=float(denom),mix=hy,detail=by.name,sha=digest(by),keys=keys,sources=sources,idx=idxs,err=err,
        K_V_restore=control,teacher=digest(raw)if cal else None)

def calibration_model(tag):
    if tag=='Q':
        import qq10
        rule=qq10.rule(131072)
    else:rule=W['spec'][tag]['rule']
    return SimpleNamespace(tag=tag,rule=rule)
@torch.no_grad()
def run_cal(job,cell):
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(1)
    tag,codec=cell.split('_');p0,fit=config(cell);check()
    d=Path(job);d.mkdir()
    m=calibration_model(tag)
    write(d/'env.json',dict(tag=tag,cell=cell,lock=digest('layouts.lock.json'),script=digest(__file__),args=sys.argv))
    for j in range(12):
        t=clock();p,seq,T,z,cap=get(m,j);sh=c.Shelf(p,codec)
        assert list(cap)==m.rule['full']and p.N>=2
        store=assemble(p,cap,T,sh,p0,fit,j,0,d/f'c{j:02d}',True)
        store.update(columns=sh.columns,sec=clock()-t,peak=torch.cuda.max_memory_allocated())
        write(d/f'i{j:02d}.json',store)
        print(j,p.N,round(store['sec'],2),store['peak']>>20,store['err'],flush=True)
        del p,sh,store,seq,z,cap
    print('completed',cell)
if __name__=='__main__':run_cal(*sys.argv[1:])