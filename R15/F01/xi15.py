"""R15: fixed-state CAL12 secondary analysis. Reuse R14 native 12 captures.
No model.forward, other split, raw image, sequence, or answer needed.
"""
from pathlib import Path
import argparse, hashlib, json, math, os, sys, time
import numpy as np
import torch
F=Path(__file__).resolve().parent
ETA=.1
DRAWS=32
SEED=1501
NAMES=('raw','half','full','equal','lo','hi','exact')
PAIRS={'temperature':(0,2),'sharp':(4,5),'half_to_full':(1,2)}
LABELS=('K','J','AV')
def require(b,msg):
    if not b:raise ValueError(msg)
def digest(p):
    require(p.resolve()==p,'no redirection')
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    require(p.resolve()==p,'no redirection')
    return json.loads(p.read_bytes())
def load(p,h):
    require(digest(p)==h,'digest differs')
    return torch.load(p,map_location='cpu',weights_only=True)
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    require(p.is_relative_to(F) and p.resolve()==p,'output redirect')
    tmp=p.with_name(p.name+'.'+str(os.getpid())+'.part')
    with tmp.open('x',encoding='utf-8')as fd:
        json.dump(obj,fd,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    os.link(tmp,p)
    tmp.unlink()
def arr(x):
    return x.detach().cpu().tolist()
def sq(x):
    return x.square().sum(-1)
def weighted(p,v):
    # Multi-query groups are contiguous. v:[kv,N,d].
    k,n,d=v.shape
    require(p.shape[-1]==n and p.shape[-2]%k==0,'GQA shape')
    g=p.shape[-2]//k
    u=p.reshape(-1,k,g,n).transpose(0,1).reshape(k,-1,n)
    return (u@v).view(k,-1,g,d).transpose(0,1).reshape(*p.shape[:-1],d)
def directions(out,target,s):
    # Last three rows: p* with current V, p* with original V, and full-mass reference.
    A=out[:len(NAMES)]
    errors=sq(A[:,None,:]-target[None,:,:])/s
    h=target[1]-target[0]
    H=sq(h)/s
    d=torch.stack([A[b]-A[a] for a,b in PAIRS.values()])
    direct=2*(d@h)/s
    deg=sq(d)*sq(h)
    cosine=(d@h)/torch.sqrt(deg.clamp_min(1e-300))
    via=torch.stack([(errors[a,1]-errors[b,1])-(errors[a,0]-errors[b,0]) for a,b in PAIRS.values()])
    err=(direct-via).abs().max()
    require(err<=1e-9*(1+errors.abs().max()),'Xi identity')
    z=arr(torch.stack((direct,cosine,sq(d)/s,deg)).T)
    rows=dict()
    for label,vals in zip(PAIRS,z):
        x,c,norm2,energy=vals
        rows[label]=dict(xi=x,cos=c if energy>1e-24 else None,d2=norm2)
    rows.update(H=float(H),error=float(err),loss={k:y for k,y in zip(NAMES,arr(errors))})
    return rows
def equal_point(history,tag):
    target='L' if tag=='Q' else 'RV'
    # f(t)=f(0)+a t^2-b t; symmetric partner to 1 is b/a-1.
    a=np.mean([r['D']/r['scale'] for r in history])
    drop=np.mean([r[target]['raw']-r[target]['full'] for r in history])
    t=float(drop/a)
    require(0<t<1,'expected symmetric pair absent')
    require(abs(t-({'B':.228134,'Q':.238011}[tag]))<1e-5,'historical point mismatch')
    return t,target
def rescale(y,spec,native=False):
    if spec is None:return y
    w=spec['weight'].to(device=y.device,dtype=torch.float32 if native else torch.float64)
    x=y.float() if native else y
    return (x*torch.pow(x.square().mean(-1,keepdim=True)+float(spec['eps']),-.5))*w
def additive_diagnostics(Y,Ybf,s):
    # A exact-attention comparison is positive if the competing action wins.
    a=Ybf-Ybf[-1]
    b=Y-Ybf
    neg=-sq(a)/s
    odd=-2*(a*b).sum(-1)/s
    even=(sq(b[-1])-sq(b))/s
    real=(sq(b[-1])-sq(Y-Ybf[-1]))/s
    mirror=(sq(b[-1])-sq(2*Ybf-Y-Ybf[-1]))/s
    r=(real-neg-odd-even).abs().max()
    rm=(mirror-neg+odd-even).abs().max()
    require(max(r,rm)<1e-9*(1+max(real.abs().max(),mirror.abs().max())),'mirror mismatch')
    return {k:v for k,v in zip(NAMES,arr(torch.stack((neg,odd,even,real,mirror),-1)))}
def random_row(p,err,alpha,W,s,j,owner):
    # One independent sign per visual row, common across heads/actions/readers of a source.
    # A separate permutation in each draw moves the full K/V-head-aligned error row.
    n=p.shape[-1];device=W.device
    rng=np.random.default_rng(np.random.SeedSequence([SEED,j,owner]))
    signs=torch.from_numpy(2*rng.integers(0,2,(DRAWS,n),dtype=np.int64)-1).to(device=device,dtype=torch.float64)
    order=torch.from_numpy(np.stack([rng.permutation(n) for _ in range(DRAWS)])).to(device)
    x=p[[0,1,2,4,5,6]]*alpha[:,None]
    # Permute the weights instead of moving the error vectors; identical joint law.
    pos=order[:,None,None,:].expand(-1,*x.shape)
    perm=x[None].expand(DRAWS,-1,-1,-1).gather(-1,pos)
    vals=[]
    for sample in (x[None]*signs[:,None,None,:],perm*signs[:,None,None,:]):
        delta=weighted(sample,err).flatten(-2)@W.T
        v=sq(delta)/s
        # Rows of each output contain absolute energy, then the difference from p* energy.
        stats=torch.stack([v.mean(0),v.std(0)/math.sqrt(DRAWS),(v[:,-1:]-v).mean(0),(v[:,-1:]-v).std(0)/math.sqrt(DRAWS)],dim=-1)
        vals.append(dict(zip(('raw','half','full','lo','hi','exact'),arr(stats))))
    return dict(sign=vals[0],perm_sign=vals[1])
def site(x,ref,kbf,vbf,V,U,center,Wraw,normspec,pr,hist,t_equal,vg,j,owner,device):
    W=Wraw.to(device).double()
    a=x['alpha'].to(device)
    z=x['z'].to(device)
    q=x['q'].double().to(device)
    text=x['text'].to(device)
    zstar=weighted(q*x['scale'],kbf.transpose(-1,-2))
    star=zstar.softmax(-1)
    astar=(zstar.logsumexp(-1)-x['logt'].to(device)).sigmoid()
    referr=max(float((candidate-ref[key].to(device)).abs().max())for key,candidate in [('zstar',zstar),('vstar',weighted(star,vbf)),('astar',astar)])
    require(referr<1e-9,'original-reference mismatch')
    beta=torch.tensor(pr['beta'],dtype=torch.float64,device=device)
    p0=z.softmax(-1)
    p1=(z*beta[:,None]).softmax(-1)
    p=torch.stack((p0,(p0+p1)*.5,p1,p0+t_equal*(p1-p0),(math.exp(-ETA)*z).softmax(-1),(math.exp(ETA)*z).softmax(-1),star))
    require((p.sum(-1)-1).abs().max()<=1e-11 and p.min()>=-1e-15,'probabilities invalid')
    kl=((zstar.log_softmax(-1)[None]-p.clamp_min(1e-300).log())*star[None]).sum(-1).mean(-1)
    s=pr['scale']
    require(s>0 and s==hist['scale'],'normalization')
    def readout(v):
        return (text[None]+a[None,:,None]*(weighted(p,v)-text[None])).flatten(-2)
    bf=readout(vbf)
    exact=bf[-1].clone()
    av=(text+astar[:,None]*(weighted(star,vbf)-text)).flatten()
    # Same affine origin for all unit/actual gain comparisons.
    bias=(text+a[:,None]*(center.repeat_interleave(q.shape[0]//center.shape[0],0)-text)).flatten()
    uni=readout(U)
    actual=readout(V)
    allv={'actual':actual,'unit':uni,'ideal_decode':bias+vg*(uni-bias),
          'amplify_original':bias+vg*(bf-bias),'original':bf}
    targets=torch.stack((exact,av))
    T=targets@W.T
    post={k:val@W.T for k,val in allv.items()}
    signals={k:directions(y,torch.cat((y[-1:],T)),s) for k,y in post.items()}
    pre=directions(actual,torch.cat((actual[-1:],targets)),s)
    diff_old=max(abs(signals['actual']['loss'][m][idx]-hist[k][m])
                 for idx,k in enumerate(('L','RV','RAV')) for m in NAMES[:3])
    # CPU decode can differ by BF16 rounding, report it separately and bound by checks on device.
    if device.type=='cuda':require(diff_old<1e-8,'GPU replay raw half full mismatch')
    post_f,rowbf=post['actual'],post['original']
    radial=additive_diagnostics(post_f,rowbf,s)
    # Check the positive-gain affine expression on two directions in one carrier.
    d_all={}
    y0=bias@W.T
    zstar1=post['unit'][-1]-y0
    borig=T[0]-y0
    for name,(i1,i2) in PAIRS.items():
        d=post['unit'][i2]-post['unit'][i1]
        default=2*vg*(d@(borig-zstar1))/s
        amplified=2*vg*(1-vg)*(d@zstar1)/s
        ideal=signals['ideal_decode'][name]['xi']
        require(abs(default+amplified-ideal)<=1e-9*(1+abs(ideal)),'affine gain failure')
        d_all[name]=dict(unit_part=float(default),extra_gain=float(amplified),rounding=signals['actual'][name]['xi']-ideal)
    # BF16 writeback replay: use the native baseline and write one analytic delta for each
    # candidate/reference. No different prefill or downstream normalization state is inferred.
    full=torch.cat((actual,targets))
    base=x['base'].to(device).flatten()
    cast=(base.double()[None]+(full-full[0])).bfloat16()
    require(torch.equal(cast[0],base),'identity endpoint')
    cast_proj=torch.nn.functional.linear(cast,Wraw.to(device))
    model_out=rescale(cast_proj,normspec,True).to(dtype=cast_proj.dtype).double()
    writeback=directions(model_out[:len(NAMES)],model_out[-3:],s)
    scale_bias=2.0
    add={}
    if normspec is not None:
        y=torch.cat((post_f,T))
        y1=rescale(y,normspec)
        add['postnorm_ideal']=directions(y1[:len(NAMES)],y1[-3:],s)
        add['radial_sensitivity']=float((rescale(y*scale_bias,normspec)-y1).norm()/y1.norm().clamp_min(1e-15))
        # Identical direction with reference norm; identical norm with reference direction.
        v0=y[-2]
        yv=y[:len(NAMES)]
        vy=torch.linalg.vector_norm(yv,dim=-1,keepdim=True)
        vnorm=v0.norm()
        require(vnorm>0 and vy.min()>0,'vanishing norm')
        sw=torch.stack((yv*vnorm/vy,v0[None,:]*vy/vnorm))
        nloss=sq(rescale(sw,normspec)-rescale(v0,normspec))/s
        add['swap_vs_J']={k:vals for k,vals in zip(NAMES,arr(nloss.T))}
    cast_stats=directions(cast_proj[:len(NAMES)].double(),cast_proj[-3:].double(),s)
    rands=random_row(p,V-vbf,a,W,s,j,owner)
    return dict(j=j,owner=owner,layer=hist['layer'],model=hist['model'],gain_V=float(vg),scale=float(s),
                beta_mean=float(beta.mean()),beta_above_one=int((beta>1).sum()),n_heads=q.size(0),
                alpha=float(a.mean()),KLpos=dict(zip(NAMES,arr(kl))),reference_error=referr,
                max_old_abs_error=diff_old,pre=pre,post=signals,cast=cast_stats,write=writeback,
                mirror=radial,xi_gain=d_all,row_random=rands,**add)

def summary(rows,tag):
    selected=({'all':lambda i:True,'early':lambda i:i<2,'late':lambda i:i>=2}
              if tag=='Q' else {'all':lambda i:True,'global':lambda i:i%5==4,
               'early':lambda i:i in (4,9,14),'first':lambda i:i==14,
               'late':lambda i:i in (19,24,29,34),'local':lambda i:i%5!=4})
    out={}
    for name,keep in selected.items():
        g=[r for r in rows if keep(r['layer'])]
        values={}
        for stage in ['pre','actual','unit','ideal_decode','amplify_original','original','cast','write']+(['postnorm_ideal'] if 'postnorm_ideal' in g[0] else []):
            def pick(r):
                return r[stage] if stage in r else r['post'][stage]
            data=[pick(r) for r in g]
            v={}
            for key in PAIRS:
                y=np.array([r[key]['xi'] for r in data])
                d=y.reshape(12,-1).mean(1)
                cos=[r[key]['cos'] for r in data if r[key]['cos'] is not None]
                v[key]=dict(pos=int(sum(y>1e-10)),neg=int(sum(y< -1e-10)),
                    mean=float(y.mean()),mean_abs=float(abs(y).mean()),median=float(np.median(y)),
                    parent_pos=int(sum(d>1e-10)),parent_neg=int(sum(d< -1e-10)),
                    mean_cos=float(np.mean(cos)) if cos else None,cos_n=len(cos),page_means=d.tolist())
            ls=np.array([[r['loss'][k] for k in NAMES] for r in data])
            delta=np.argmin(ls[:,:3,1],1)-np.argmin(ls[:,:3,0],1)
            v['choices']=dict(up=int(sum(delta>0)),down=int(sum(delta<0)),same=int(sum(delta==0)))
            v['mean_loss']=dict(zip(NAMES,ls.mean(0).tolist()))
            v['full_better_than_exact_J']=int((ls[:,2,1]+1e-8<ls[:,6,1]).sum())
            v['raw_better_than_exact_J']=int((ls[:,0,1]+1e-8<ls[:,6,1]).sum())
            values[stage]=v
        out[name]=dict(n=len(g),heads=sum(r['n_heads'] for r in g),beta_above=sum(r['beta_above_one'] for r in g),
                       beta_mean=float(np.mean([r['beta_mean'] for r in g])),stages=values)
    return out

def run(tag,device,rms_path,output):
    from capture14 import old,raw_cal
    from pack12 import scale
    from view14 import inspect_archive
    r14=F.parents[1]/'R14/Pilot01'
    assert tag in ('Q','B') and __debug__
    require(old.G.W_HASH=='4e475ecc6b586422227708dfc24f850ae51167ffb7ea96164f396054b64dbd3a','allow list')
    wpath=r14/'private'/('weights_'+tag)
    spec=read(wpath/'weights.json')
    rot=old.r.policy(old.tables[tag+'_rot'])
    normspec=None;norm_sha=None
    if tag=='B' and rms_path:
        path=F/rms_path
        require(path.resolve().is_relative_to(F/'private'),'RMS outside protected area')
        norm_sha=digest(path)
        normspec=load(path,norm_sha)
    W=[];history=[]
    for i,owner in enumerate(spec['rule']['owner']):
        W.append(load(wpath/f'w{i:02d}.pt',spec['weights'][str(i)]['sha']))
        block=read(r14/f'public/evalA/{tag}/sites{i:02d}.json')
        require(block['lock']==digest(r14/'implementation.lock.json'),'old lock')
        history.append(block['rows'])
    equal,which=equal_point(sum(history,[]),tag)
    rows=[];start=time.monotonic()
    for j in range(12):
        old.G.legal(tag,j,True)
        meta=old.G.calmeta(tag,j)
        fp=old.G.fileok(old.G.calpath(tag,j)/f'c{j:02d}.pt',meta['tensor'])
        bf=load(fp,meta['tensor'])
        raw,sha=raw_cal(tag,j,'12')
        cols=inspect_archive(raw,spec['rule'],'12',sha)
        pub=read(r14/f'public/capA/{tag}/{j:02d}.json')
        xs=load(r14/f'private/capA/{tag}/{j:02d}.low.pt',pub['files']['low'])
        refs=load(r14/f'private/capA/{tag}/{j:02d}.score.pt',pub['files']['score'])
        bundle=read(r14/f'public/fitA/{tag}/params_{j}.json')
        require(bundle['fold']==j and bundle['implementation']==digest(r14/'implementation.lock.json'),'fold')
        s,n=cols.s,cols.N
        require(s==bf['s'] and n==bf['N'] and sha==pub['receipt'],'archive binding')
        parts={}
        for i,owner in enumerate(spec['rule']['owner']):
            if owner not in parts:
                k0,v0=bf['full'][owner]
                _,buf,h,d,b=cols[owner][1]
                rawcenter=bytearray(buf[2*s*h*d:2*(s+1)*h*d])
                center=torch.frombuffer(rawcenter,dtype=torch.bfloat16).view(h,d).to(device).double()
                gv=rot[1,2] if owner in spec['rule']['sources']['global'] else 1.
                unit=scale(buf,owner,1,1.,h,d,b,s,n,'rot',device)[0,:,s:s+n].double()
                act=scale(buf,owner,1,gv,h,d,b,s,n,'rot',device)[0,:,s:s+n].double() if gv!=1 else unit
                parts[owner]=(k0[0,:,s:s+n].to(device).double(),v0[0,:,s:s+n].to(device).double(),act,unit,center,gv)
            kbf,vbf,V,U,mu,g=parts[owner]
            oldrow=history[i][j]
            require(oldrow['j']==j and oldrow['physical']==xs[i]['owner']==owner and oldrow['layer']==i,'source map')
            pr=bundle['params'][i]
            require(j not in pr['train'],'temperature fold')
            norm=normspec[i] if normspec is not None else None
            answer=site(xs[i],refs[i],kbf,vbf,V,U,mu,W[i],norm,pr,oldrow,equal,g,j,owner,device)
            rows.append(answer)
        del xs,bf,refs,parts
        print('Xi',tag,j,'seconds',round(time.monotonic()-start,1),flush=True)
    require(len(rows)=={'B':420,'Q':336}[tag],'coverage')
    sums=summary(rows,tag)
    if device.type=='cuda':
        refidx=0 if which=='L' else 1
        ls=sums['all']['stages']['actual']['mean_loss']
        require(abs(ls['equal'][refidx]-ls['full'][refidx])<1e-8,'average equal-pair mismatch')
    return dict(schema='Xi15-v1',tag=tag,eta=ETA,draws=DRAWS,seed=SEED,
        equation='2*dot(Yplus-Yminus,TJ-TK)/s. Plus always sharper only for sharp. Numerical signs use 1e-10.',
        label_order=list(LABELS),mirror_fields=['pure_K','odd','even','delta_real','delta_mirror'],
        row_random_fields=['energy_mean','mc_se','exact_minus_action_mean','mc_se_difference'],
        row_random_scope='32 MC draws per physical source and parent with seeds reused across readers, common alignment for values and actions. Not samples.',
        swap_fields=['retain_direction_match_target_norm','retain_norm_match_target_direction'],
        stages='pre concat, post linear, cast BF16 carrier delta and projection, write BF16 after attention norm if supplied, otherwise cast. No new forward.',
        scale='All stage errors and Xi use R14 same fold projection scale; pre and normalized magnitudes are diagnostics, not comparable in absolute units.',
        references='K is candidate V and exact attention, J is original V with same mass, AV is also original mass. All states fixed from original low trajectory.',
        device=device.type,source=digest(Path(__file__).resolve()),r14_lock=digest(r14/'implementation.lock.json'),rms=norm_sha is not None,
        paired_t=equal,paired_target=which,max_old_abs_error=max(r['max_old_abs_error'] for r in rows),
        max_reference_error=max(r['reference_error'] for r in rows),seconds=time.monotonic()-start,
        summary=sums,rows=rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',choices=['B','Q'])
    parser.add_argument('device',nargs='?',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--rms',default='private/xi_rms_B.pt',help='Use --no-rms if norm weights are unavailable, and do not claim measured writeback.')
    parser.add_argument('--no-rms',action='store_true')
    parser.add_argument('--label',type=str,default='')
    a=parser.parse_args()
    require(not a.label or a.label.isalnum(),'bad run label')
    p=F/'public'/('xi_'+a.tag+a.label+'.json')
    require(not p.exists(),'output exists')
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    with torch.no_grad(): r=run(a.tag,torch.device(a.device),None if a.no_rms else a.rms,p)
    write(p,r)
    print('XI_READY',a.tag,r['source'],len(r['rows']),flush=True)
