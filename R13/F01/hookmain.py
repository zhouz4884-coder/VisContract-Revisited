"""R13 live carrier hook. Apply the analytic difference to the native output of the shape carrier."""
import torch,math
from base13b import r
import opt13final as opt13
from types import SimpleNamespace
kernel=r.mech.kernel
native=r.mech.base_apply
active=None
GRID=('LLL','LLH','LHL','LHH','HLL','HLH','HHL','HHH')
ARM=GRID+('21','R','S','LLI','HHI')
def carrier(a):
    if a in ('21','D21'):return '21'
    if a in ('Pr','HHI') or (a in GRID and a[1]=='H') or a.startswith('HR'):return '22'
    return '12'
def init(d,a,method='scatter',verify=False,fit=None):
    return SimpleNamespace(d=d,a=a,method=method,verify=verify,fit=fit,seen=[],checks=[],aggs={},maxes={},visits=0,turn=1,step=0,tcalls=0)
def acc(x,k,v):
    x.aggs[k]=x.aggs.get(k,0)+v.detach()
def peak(x,k,v):
    v=v.detach()
    x.maxes[k]=torch.maximum(x.maxes[k],v) if k in x.maxes else v
def finish(x,calls):
    target=list(range(len(x.d.pl['owner'])))
    assert x.seen==target*calls,(x.a,x.d.j,len(x.seen),calls)
    log=dict(arm=x.a,calls=calls,layers=len(target),positions=x.visits,implementation=x.method,carrier=carrier(x.a))
    for k,v in {**x.aggs,**x.maxes}.items():
        assert torch.isfinite(v).all(),(x.a,k)
        log[k]=v.tolist()
    assert log.get('vision_bias',0)==0 and not log.get('invalid',0),log
    if x.verify:
        assert log['fp64']<=1e-9 and log['scope_error']<=1e-9 and log['scope32']<=1e-5 and log['fp32_reduce']<=1e-4,log
    return log
def index(w,order):
    return torch.zeros_like(w).scatter_(2,order,w)
def norm(x):return torch.linalg.vector_norm(x,dim=-1,keepdim=True)
def grouped(x,V):
    h,L,n=x.shape;g=V.size(0)
    return (x.reshape(g,h//g*L,n)@V).reshape(h,L,-1)
def gather_v(V,order):
    H,L,n=order.shape;h=V.shape[0]
    # selection in a flattened array avoids a H*L*N*D repeat of the input
    idx=(torch.arange(H,device=V.device)//(H//h))[:,None,None]*n+order
    return V.reshape(-1,V.shape[-1]).index_select(0,idx.flatten()).reshape(H,L,n,-1)
def by_rank(w,order,V):
    H,L,N=w.shape;D=V.size(-1)
    per=max(1,12000000//(H*N*D))
    out=[]
    for b in range(0,L,per):
        val=gather_v(V,order[:,b:b+per])
        out.append((w[:,b:b+per,None,:]@val).squeeze(-2))
    return torch.cat(out,1)

def read(x,q,K,V,mask,scale,layer,owner,kind,typ,check=False,locked=False):
    # R11/R12 unpadded prefix. All visual rows are visible in the frozen windows.
    d=x.d;s,e=d.p.s,d.p.start
    assert s>=1 and e>s and K.shape[2]>e
    H,L,D=q.shape[1:];g=K.size(1);n=e-s
    assert H%g==0
    z=q[0].to(typ).reshape(g,H//g*L,D)
    def scores(k):return ((z@k[0].to(typ).transpose(-2,-1))*scale).view(H,L,-1)
    def key(layout):return d.packs[layout][owner][0][:,:,s:e]
    a=x.a
    tx=scores(torch.cat([K[:,:,:s],K[:,:,e:]],2))
    tx+=torch.cat([mask[0,:,:,:s],mask[0,:,:,e:]],-1).to(typ)
    logzt=torch.logsumexp(tx,-1,keepdim=True)
    near=a in ('S','R','Q','Pr','Xr') or a.startswith('D')
    whole=check or near or a in ('LHL','LHH','HLL','HLH')
    # Do not query an unused carrier if the full counterfactual is not needed.
    zz={}
    if a in ('D12','D21'):
        zz['L' if a=='D12' else 'H']=scores(K[:,:,s:e])
    else:
        for k in ('L','H'):
            zz[k]=scores(key('12' if k=='L' else '21'))
    mass={k:(v.logsumexp(-1,keepdim=True)-logzt).sigmoid() for k,v in zz.items()}
    pp={k:v.softmax(-1) for k,v in zz.items()}
    v=V[0,:,s:e].to(typ)
    if carrier(a)=='21':
        assert a in ('21','D21')
    car='H' if carrier(a) in ('22','21') else 'L'
    pc=pp[car];ac=mass[car];mc=grouped(pc,v)
    need_text=(whole or a not in ('LLH','HHL','HHI','LLI'))
    if need_text:t=grouped(tx.softmax(-1),torch.cat([V[0,:,:s],V[0,:,e:]],1).to(typ))
    else:t=None
    def output(m,alpha):return t+alpha*(m-t)
    def rev(k):return n-1-zz[k].flip(2).argsort(dim=-1,descending=True,stable=True)
    def order(k):
        if kind=='reverse' or kind=='reverse'+k:return rev(k)
        return zz[k].argsort(dim=-1,descending=True,stable=True)
    pi={k:order(k)for k in ('L','H')} if a not in ['R','S','D12','D21'] or check else {}
    if check:
        if typ==torch.float64:x.refpi=pi
        if typ==torch.float32:
            if locked:pi=x.refpi
            else:
                for k in pi:acc(x,'rank32moves',(pi[k]!=x.refpi[k]).sum())
    def shifted(b,c):
        order_b=pi[b];w=pp[b].gather(2,order_b)
        if kind=='gather':return by_rank(w,pi[c],v)
        return grouped(index(w,pi[c]),v)
    if check and not locked:
        # full matrix always checked at shared inputs, not between autonomous trajectories
        gap=[]
        for b in 'LH':
            w=pp[b].gather(2,pi[b])
            for c in 'LH':
                p=index(w,pi[c])
                gap.append((p.gather(2,pi[c])-w).abs().amax())
                gap.append((p.sum(2)-1).abs().amax())
        peak(x,'scope_error' if typ==torch.float64 else 'scope32',torch.stack(gap).max())
    if a in GRID or a=='21':
        u,b,c='HHH' if a=='21' else a
        ma=shifted(b,c) if b!=c or check or kind=='gather' else mc
        # for same mass the text contribution cancels identically
        delta=mass[u]*(ma-mc) if u==car else mass[u]*(ma-t)-ac*(mc-t)
    elif a in ['LLI','HHI'] or a.startswith(('LR','HR')):
        b=a[0]
        w=pp[b].gather(2,pi[b])
        first=index(w,pi['L'])
        if a[1]=='R':
            from rand13 import match
            target=index(w,pi['H'])
            moved,record=match(first,target,mass[b],d.m.tag,d.j,x.turn,x.step,layer,b,int(a[2:]))
            if not check:acc(x,'random',record)
        else:
            moved=index(first.gather(2,pi['H']),pi['L'])
        if kind=='gather':
            # inverse operator, directly gather where the mass of each logical position goes
            if a[1]=='R':ma=by_rank(moved.gather(2,pi[b]),pi[b],v)
            else:ma=by_rank(first.gather(2,pi['H']),pi['L'],v)
        else:ma=grouped(moved,v)
        delta=ac*(ma-mc)
    elif near:
        perhead=d.mu[owner].to(typ).repeat_interleave(H//g,0)[:,None,:]
        if a in ('D12','D21'):
            item=x.fit[str(layer)]
            w=(zz[car]*item.get('temperature',1.)).softmax(-1)
            ma=grouped(w,v)
            aa=(zz[car].logsumexp(-1,keepdim=True)-logzt+item['bias']).sigmoid()
            delta=aa*(perhead+item.get('gain',1.)*(ma-perhead)-t)-ac*(mc-t)
        else:
            ll=grouped(pp['L'],v)
            hh=grouped(pp['H'],v)
            target=output(hh,mass['H'])
            if a in ('R','Pr','Xr'):
                m=ll if a=='R' else shifted('H','L') if a=='Pr' else shifted('L','H')
                h=m-perhead
                r1=norm(h);r2=norm(hh-perhead)
                ok=r1>(1e-8*torch.maximum(norm(m),norm(perhead)).clamp_min(1.))
                ratio=torch.where(ok,r2/r1.clamp_min(1e-30),1.)
                candidate=output(perhead+h*ratio,mass['H'])
                if not check:
                    e2=r2.square()
                    acc(x,'ray',torch.stack([r1.new_tensor(r1.numel()),(~ok).sum(),e2.sum(),
                          (e2*(~ok)).sum(),(e2*((ratio<.5)|(ratio>2))).sum(),ratio.sum(),ratio.square().sum(),(ratio<.5).sum(),(ratio>2).sum()]))
                    peak(x,'max_gain',ratio.max())
            elif a=='S':
                sol=opt13.s_project(t,perhead,ll,target)
                candidate=sol['S']
            elif a=='Q':
                # chunk the gathered values even for Qwen's long visual prefixes
                chunk=max(1,13500000//(n*D*H))
                ans=[]
                for start in range(0,L,chunk):
                    j=slice(start,start+chunk)
                    vv=gather_v(v,pi['L'][:,j])
                    mhl=(pp['H'][:,j].gather(2,pi['H'][:,j])[:,:,None,:]@vv).squeeze(-2)
                    sol=opt13.q_project(vv,t[:,j],perhead,ll[:,j],target[:,j],output(ll,mass['L'])[:,j],
                                            t[:,j]+mass['H'][:,j]*(mhl-t[:,j]),steps=256)
                    ans.append(sol['Q'])
                    if not check:
                        ok=~sol['degenerate']
                        acc(x,'Qbounds',torch.stack([ok.sum().double(),(~ok).sum(),(ok&~sol['converged']).sum(),
                                 sol['lower'].sum(),sol['upper'].sum(),sol['ES'].sum(),sol['steps'].double().sum()]))
                candidate=torch.cat(ans,dim=1)
            else:raise KeyError(a)
            delta=candidate-output(mc,ac)
    else:raise ValueError(a)
    if not check and kind=='scatter' and a in ('LLH','HHL','LLI','HHI'):
        # Test simultaneous reverse tie break through actual output casting.
        if a in ('LLH','HHL'):
            perm=rev(a[2])
            moved_alt=index(pc.gather(2,pi[car]),perm)
        else:
            lo,hi=rev('L'),rev('H')
            w=pc.gather(2,pi[car])
            f_alt=index(w,lo)
            moved_alt=index(f_alt.gather(2,hi),lo)
        delta_alt=ac*(grouped(moved_alt,v)-mc)
        peak(x,'tie_delta',(delta_alt-delta).abs().amax())
        x.tie_alt={'both':delta_alt}
        if a in ('LLI','HHI'):
            for mode,l,h in [('L',lo,pi['H']),('H',pi['L'],hi)]:
                base_alt=index(w,l)
                changed=index(base_alt.gather(2,h),l)
                x.tie_alt[mode]=ac*(grouped(changed,v)-mc)
    if check:
        if typ==torch.float64 and kind=='scatter':
            # Same input weight, permute then sum V in fp32 vs fp64. 
            for b,c in [('L','H'),('H','L')]:
                prob=index(pp[b].gather(2,pi[b]),pi[c])
                ref64=grouped(prob,v)
                single=grouped(prob.float(),v.float()).double()
                peak(x,'fp32_reduce',((ref64-single).norm(dim=-1)/(1+ref64.norm(dim=-1))).amax())
        return delta,mc,ac,t
    return delta

def apply(cn,orig,mod,i,q,K,V,mask,kw,omit):
    x=active
    if x is None:return native(cn,orig,mod,i,q,K,V,mask,kw,omit)
    p=x.d.p;owner=x.d.pl['owner'][i]
    assert q.shape[0]==1 and q.dtype==torch.bfloat16 and not kw.get('softcap') and not kw.get('dropout',0.)
    assert K.shape==V.shape and mask.shape[-1]==K.size(2) and p.start<K.size(2)
    if x.d.m.tag!='Q':assert K.size(2)<x.d.m.rule['window']
    if i==0:
        x.step=x.tcalls;x.tcalls+=1
    x.seen.append(i);x.visits+=q.size(1)*q.size(2)
    # Always use the native SDPA of the chosen shape as carrier (exactly identical endpoints).
    base,w=native(cn,orig,mod,i,q,K,V,mask,kw,omit)
    scale=float(kw['scaling'])
    peak(x,'vision_bias',mask[...,p.s:p.start].abs().amax())
    raw=base[0].transpose(0,1)
    if x.verify:
        assert x.a not in ('D12','D21'), 'no two-donor checks in donor-free path'
        # Compare FP32 reduction of IDENTICAL probability inputs separately from re-scoring in FP32.
        pass
        check=[]
        for kind in ['scatter','gather']:
            for typ in [torch.float64,torch.float32]:
                delta,mc,ac,t=read(x,q,K,V,mask,scale,i,owner,kind,typ,True)
                check.append((delta,t+ac*(mc-t)+delta))
        fixed=[]
        for kind in ['scatter','gather']:
            u,vv,aa,tx=read(x,q,K,V,mask,scale,i,owner,kind,torch.float32,True,True)
            fixed.append((u,tx+aa*(vv-tx)+u))
        x.refpi=None
        for k in range(2):
            ref=check[0][k]
            peak(x,'fp64',((check[2][k]-ref).norm(dim=-1)/(1+ref.norm(dim=-1))).max())
            for v0 in fixed:
                peak(x,'fp32norm',((v0[k].double()-ref).norm(dim=-1)/(1+ref.norm(dim=-1))).max())
            for iz in (1,3):
                peak(x,'fp32free',((check[iz][k].double()-ref).norm(dim=-1)/(1+ref.norm(dim=-1))).amax())
                peak(x,'fp32',((check[iz][k].double()-ref).abs()/(1e-5+1e-4*ref.abs())).max())
        peak(x,'native_gap',(raw.double()-(check[0][1]-check[0][0])).abs().max())
    if x.a in ('LLL','HHH','21'):
        if x.verify:
            peak(x,'identity',check[0][0].abs().max())
        return base,w
    typ=torch.float64
    adjust=read(x,q,K,V,mask,scale,i,owner,x.method,typ)
    out=(raw.double()+adjust).to(q.dtype)
    if hasattr(x,'tie_alt'):
        for zone,dd in x.tie_alt.items():
            alt=(raw.double()+dd).to(q.dtype)
            acc(x,'tie_cast' if zone=='both' else 'tie_'+zone,(out!=alt).any(-1).sum())
        del x.tie_alt
    peak(x,'max_move',adjust.abs().amax())
    acc(x,'changed',(out!=raw).any(-1).sum())
    acc(x,'invalid',(~torch.isfinite(out)).any(-1).sum())
    return out.transpose(0,1)[None].contiguous(),w

def context(d,arm,method='scatter',verify=False,fit=None):
    global active
    assert active is None
    a=carrier(arm)
    fold={'C':{str(i):[0.]*d.packs[a][d.pl['owner'][i]][0].size(1) for i in d.m.rule['full']}}
    h=kernel.make(d.p,[(d.packs[a],d.pl['layouts'][a],'0')],fold)
    active=init(d,arm,method,verify,fit)
    kernel.apply=apply
    return h
def clean():
    global active
    kernel.apply=native
    active=None

def simple(d,arm,turn=1,method='scatter',verify=False):
    h=context(d,arm,method,verify)
    try:
        active.turn=turn
        y=r.x.ready(h,d.histories[turn-1])[0,0]
        a=finish(active,1)
        return y,a
    finally:clean()

def gen(d,arm,method='scatter',verify=False,fit=None):
    global active
    h=context(d,arm,method,verify,fit)
    seq,second=d.histories
    now=active
    try:
        first,y1,log=r.older.gen(h,d.m,[seq]);a=y1[0]
        now.turn=2;now.tcalls=0
        counter=init(d,arm,method,verify,fit);counter.turn=2;active=counter
        z2=r.x.ready(h,second)[0,0]
        active=now
        separate=finish(counter,1)
        own=d.p.seq(1,a['text'])
        now.tcalls=0
        last,y2,log2=r.older.gen(h,d.m,[own])
        n=log[0]['length']+log2[0]['length']+1
        checks=finish(now,n-1)
        checks['teacher_only']=separate
        checks['calls']+=separate['calls']
        z1=first[0]
        rec=r.x.outrec(a,y2[0],seq,own,r.x.loss(z1,z1),r.x.loss(z2,z2))
        rec.update(sequence=[log[0],log2[0]],sha=[r.older.hash_tensor(t) for t in (z1,z2,last[0])],checks=checks)
        return rec,torch.stack([z1,z2])
    finally:clean()
