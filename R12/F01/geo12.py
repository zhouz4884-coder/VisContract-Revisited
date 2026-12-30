"""R12 fixed BF teacher geometry. No dataset/answer reader, network or old experiment import.
q in exec10.watch has already been scaled. Last unpadded suffix query only.
"""
from __future__ import annotations
import hashlib,json,math,os,re,time
from pathlib import Path
import numpy as np
import torch
from types import SimpleNamespace as Box

EPS=1e-12
if not __debug__:raise RuntimeError("assertions required")

def norm(x):return x.square().sum(-1)
def dot(x,y):return (x*y).sum(-1)
def rel(a,b,scale=0):return (a-b).abs()/(1+a.abs()+b.abs()+scale)
def soft(x):return torch.logaddexp(torch.zeros_like(x),x)
def bern(x,y):return x.sigmoid()*(soft(-y)-soft(-x))+(-x).sigmoid()*(soft(y)-soft(x))

def center(z):
    a=z.amax(-1)
    x=z-a[...,None]
    l=x.logsumexp(-1)
    return Box(hi=a,l=l,res=x,lp=x-l[...,None],p=x.softmax(-1))

def contrast(a,b):return (a.hi-b.hi)+(a.l-b.l)
def tile(w,v):
    # [kv,qg,n] x [kv,n,d]. Bound sequential accumulation to 32 terms.
    h,g,n=w.shape;d=v.shape[-1]
    if n<=32:return w@v
    m=(n+31)//32
    if n%32:
        w=torch.nn.functional.pad(w,(0,m*32-n))
        v=torch.nn.functional.pad(v,(0,0,0,m*32-n))
    a=w.reshape(h,g,m,32).transpose(1,2)
    b=v.reshape(h,m,32,d)
    return (a@b).sum(1)

def prep(q,k):
    # R11 arithmetic: FP32 QK from captured scaled q. Separate FP64 dot check.
    z=(q.float()@k.float().transpose(-2,-1))
    ref=q.double()@k.double().transpose(-2,-1)
    x=center(z.double());f=center(z);d=center(ref)
    x.z=z.double();x.f=f;x.ref=d
    x.qk_error=(x.z-ref).abs().amax(-1)
    return x

def joint(z,m,tx,v,tv,bias,fp32=False):
    # Independent, joint visual / nonvisual softmax with a common center.
    # log Z_target = hi_m + l_m + bias. Avoid forming the large sum in FP32.
    a=m.hi-tx.hi
    d=a+bias
    left=z.res+((d.clamp_max(0))+(m.l-z.l))[...,None]
    right=tx.res-d.clamp_min(0)[...,None]
    w=torch.cat((left,right),-1).softmax(-1)
    vv=torch.cat((v,tv),-2)
    return tile(w,vv) if fp32 else w@vv

def project(err,W,chunk):
    # [arms,head,d], multiply each error by its own column block of O.
    # Also measure the squared norm AFTER summing heads, which retains cross terms.
    n,h,d=err.shape
    assert W.ndim==2 and W.shape[1]==h*d and chunk>0
    a=err.transpose(0,1).contiguous()
    total=err.new_zeros((n,h));merged=err.new_zeros(n)
    for lo in range(0,W.size(0),chunk):
        block=W[lo:lo+chunk].double()
        y=(a@block.reshape(-1,h,d).permute(1,2,0)).transpose(0,1)
        total+=norm(y)
        merged+=norm(y.sum(1))
    return total,merged[:,None].expand(n,h)

def _blocks(pk,p):
    if isinstance(pk,(tuple,list))and len(pk)==2 and isinstance(pk[0],int):
        assert pk[0]==p.start
        pk=pk[1]
    return pk

def _rules(g,cal,uniform):
    # name, mass donor, conditional content donor, V decoder, additive bias
    rules=[('00','L','L','L',0),('10','P','P','L',0),
           ('01','L','L','P',0),('11','P','P','P',0),
           ('BF','F','F','F',0),('ISO_L','L','L','F',0),('ISO_P','P','P','F',0),
           ('BFK_L','F','F','L',0),('BFK_P','F','F','P',0)]
    if g:rules.extend([('G','G','G','L',0),('ISO_G','G','G','F',0)])
    if cal:rules.extend([('C','L','L','L',1),('ISO_C','L','L','F',1)])
    if uniform and g:
        rules.extend([('C1_GL','P','L','P',0),('C1_LG','L','P','P',0)])
    if not uniform and g:
        rules.extend([('C2_LG','L','G','L',0),('C2_GL','G','L','L',0),
                      ('C2_BL','F','L','L',0),('C2_BG','F','G','L',0)])
    return rules

def _vterms(z,a,vv,mu,b,t,truth):
    # No sequence x sequence matrix. Diagonal retained explicitly even for LS.
    m0=z.p@vv['L']; m1=z.p@vv['P'];mf=z.p@vv['F']
    d=a[...,None]*(m0-mu)
    y0=a[...,None]*(m0-t);y1=a[...,None]*(m1-t)
    yk=a[...,None]*(mf-t)
    nv=dot(d,yk-y0);nk=dot(d,truth-yk);den=norm(d)
    diag=(z.p.square()@dot(vv['L']-mu,vv['F']-vv['L'])[...,None]).squeeze(-1)*a.square()
    ideal=y0+(b-1)*d
    e0=norm(y0-truth);e1=norm(y1-truth);ep=norm(ideal-truth)
    ev=norm(yk-y0);ek=norm(yk-truth)
    poly=e0-2*(b-1)*(nv+nk)+(b-1)**2*den
    active=den>EPS;safe=torch.where(active,den,torch.ones_like(den))
    return dict(V_num=nv,K_num=nk,d2=den,V_diag=diag,V_cross=nv-diag,
            V_zero=(~active).double(),V_zero_energy=den*(~active),
            V_num_ok=nv*active,K_num_ok=nk*active,d2_ok=den*active,
            V_E0=e0,V_E_fit=e1,V_E_ideal=ep,V_round_signed=e1-ep,V_round2=norm(y1-ideal),
            V_given_K=ev,K_given_V=ek,VK_cross=2*dot(y0-yk,yk-truth),
            V_normal_eq=rel(nv+nk,dot(d,truth-y0),nv.abs()+nk.abs()),
            V_poly_check=rel(ep,poly,e0+den+(nv+nk).abs()),
            V_inner_check=rel(e0,ev+ek+2*dot(y0-yk,yk-truth),ev+ek),
            V_perpoint_opt_E=e0-(nv+nk).square()/safe*active)

def _rowstats(orig,default,actual,center0,g):
    r=orig-center0;rh=default-center0;a=norm(r);b=norm(rh);xy=dot(r,rh)
    ok=a>EPS;ab=(a*b).clamp_min(1e-300)
    coef=xy/torch.where(ok,a,torch.ones_like(a))
    co=torch.where(ok&(b>EPS),xy.square()/ab,torch.zeros_like(a))
    delta=actual-(center0+g*rh)
    return torch.stack([a,b,xy,ok.double(),coef*ok,co,xy-b,norm(default-orig),norm(actual-orig),norm(delta)],-1)
ROWFIELDS=('orig_energy','decoded_energy','inner','valid','contraction','cos2','LS_diag','default_E','fit_E','round_E')
def _row_reduce(x):
    # By KV head; all position-level moments are included, no reweighting by image length.
    mu=x.mean(-2);sd=x.std(-2,unbiased=False)
    return torch.stack((mu,sd,x.amin(-2),x.amax(-2)),1)

def _site(qkv,K,V,prefix,mu,b,off,rules,W,chunk):
    q,k,v=qkv;kp,vp=prefix
    assert q.ndim==4 and q.size(0)==1 and k.shape==v.shape
    assert k.size(0)==1 and q.size(-1)==k.size(-1)and q.size(1)%k.size(1)==0
    assert q.size(2)==k.size(2)>0 and q.dtype==torch.float32
    h=k.size(1);H=q.size(1);D=q.size(-1);g=H//h
    q=q[0,:,-1].contiguous().reshape(h,g,D)
    # At last prediction on unpadded GLOBAL heads, every prefix and suffix key is visible.
    kt=torch.cat((kp,k[0]),1);vt=torch.cat((vp,v[0]),1)
    assert kt.size(1)>0 and K['F'].size(1)>0
    tx=prep(q,kt)
    t=tx.p@vt.double();t32=tile(tx.f.p,vt.float());tr=tx.ref.p@vt.double()
    z={name:prep(q,x) for name,x in K.items()}
    vv={name:v.double() for name,v in V.items()}
    Z=z['F'];ell=contrast(Z,tx);alpha=ell.sigmoid()
    truth=alpha[...,None]*(Z.p@vv['F']-t);A=norm(truth)
    tied=(Z.z==Z.z.amax(-1,keepdim=True)).sum(-1)>1
    base_entropy=-dot(Z.p,Z.lp)
    fields=[];errors=[];terms={};cache={}
    for name,i,j,w,flag in rules:
        bp=off if flag else torch.zeros_like(off)
        zm=z[i];zc=z[j];ev=zc.z-Z.z
        ellh=contrast(zm,tx)+bp;ah=ellh.sigmoid()
        m=zc.p@vv[w];cur=ah[...,None]*(m-t);e=cur-truth
        B=norm(cur);E=norm(e);errors.append(e.reshape(H,D))
        active=A>EPS;safe=torch.where(active,A,torch.ones_like(A))
        ab=dot(truth,e)
        beta=ab/safe*active
        para=beta[...,None]*truth
        epara=norm(para);eperp=norm(e-para)
        delta=contrast(zm,Z)+bp
        shift=contrast(zm,zc)+bp
        mean_e=dot(Z.p,ev)+shift
        ikl=dot(Z.p,Z.lp-zc.lp)
        delta_raw=contrast(zc,Z)
        # A mixed arm has a common shift chosen from a different mass rule.
        # The correction cancels inside conditional KL and affects only the partition.
        eq=rel(delta,mean_e+ikl,ev.abs().amax(-1)+shift.abs())
        tie=(zc.z==zc.z.amax(-1,keepdim=True)).sum(-1)>1
        hit=(Z.z.argmax(-1)==zc.z.argmax(-1))
        overlap=((Z.z==Z.z.amax(-1,keepdim=True))&(zc.z==zc.z.amax(-1,keepdim=True))).any(-1)
        if (i,j,flag)not in terms:
            terms[i,j,flag]=_vterms(zc,ah,vv,mu.double(),b,t,truth)
        # Separate QK dot-rounding effects from algebra on the same FP32 logits.
        y=cur+t
        yjoint=joint(zc,zm,tx,vv[w],vt.double(),bp)
        am=(contrast(zm.f,tx.f)+bp.float()).sigmoid()
        if (j,w)not in cache:cache[j,w]=tile(zc.f.p,V[w].float())
        yf=am[...,None]*cache[j,w]+(1-am[...,None])*t32
        yjoint32=joint(zc.f,zm.f,tx.f,V[w].float(),vt.float(),bp.float(),True)
        refa=(contrast(zm.ref,tx.ref)+bp).sigmoid()
        ref=refa[...,None]*(zc.ref.p@vv[w])+(1-refa[...,None])*tr
        err32=(yf-yjoint32).abs()
        ratio=err32/(1.e-5+1.e-4*yjoint32.abs())
        stat=dict(alpha=alpha,alpha_read=ah,bias=ah-alpha,mae=(ah-alpha).abs(),bern=bern(ell,ellh),
            KL_in=ikl,entropy_bf=base_entropy,entropy=-dot(zc.p,zc.lp),
            top1=hit.double(),top1_overlap=overlap.double(),tie=tie.double(),tie_bf=tied.double(),
            ell=ell,ell_read=ellh,mean_e=mean_e,delta_vis=delta,delta_vis_raw=delta_raw,
            mass_shift=shift,delta_text=ell*0,delta_check=eq,
            E=E,A=A,B=B,beta=beta,A_weight=ab*active,A_valid=A*active,
            E_parallel=epara,E_orthogonal=eperp,A_zero=(~active).double(),A_zero_energy=A*(~active),
            beta_pos=((beta>0)&active).double(),beta_neg=((beta<0)&active).double(),
            beta_polar=rel(B-A-E,2*ab,A+B+E),beta_check=rel(E,epara+eperp),
            norm_bf=norm(t+truth),m_minus_t2=norm(Z.p@vv['F']-t),delta_norm=norm(m-t),
            act32_err=err32.amax(-1),fp32_ratio=ratio.amax(-1),fp32_component=ratio.argmax(-1).double(),
            fp64_ratio=rel(y,yjoint).amax(-1),fp64_component=rel(y,yjoint).argmax(-1).double(),
            fp32_vs_fp64=(yf.double()-ref).abs().amax(-1),
            fp32_vs_fp64_component=(yf.double()-ref).abs().argmax(-1).double(),
            QK_fp32_err=torch.maximum(torch.maximum(zm.qk_error,zc.qk_error),tx.qk_error),
            **terms[i,j,flag])
        names=list(stat)
        fields.append(torch.stack([x.reshape(H)for x in stat.values()],-1))
    allE=torch.stack(errors)
    phead,psum=project(allE,W,chunk)
    val=torch.cat((torch.stack(fields),phead[...,None],psum[...,None]),-1)
    return val,names+['E_proj_head','E_proj_joint']

def _matrix(m,r):
    if hasattr(m,'lm') and hasattr(m.lm,'layers'):
        return m.lm.layers[r].self_attn.o_proj.weight.detach()
    if hasattr(m,'net') and hasattr(m.net,'modules'):
        for layer in m.net.modules():
            if m.layers.get(id(layer))==r:return layer.o_proj.weight.detach()
    raise ValueError('missing o_proj block for reader '+str(r))

def _center(x,y,codec):
    return x.float().mean(-2,keepdim=True).bfloat16()if codec=='rot'else y.float().mean(-2,keepdim=True)

def _sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        while q:=f.read(1<<20):h.update(q)
    return h.hexdigest()

def _targets(plan,layout):
    if layout in ('12','21'):return list(range(len(plan['groups']))),layout
    z=re.fullmatch('A22_([KV])([0-9]+)',layout)
    assert z and int(z[2])<len(plan['groups'])
    return [int(z[2])],('12' if z[1]=='K'else '21')

def _merge(x,names):
    # Already equal over heads, readers, teacher turns. Never average per-head ratios.
    row=dict(zip(names,map(float,x)))
    d=row['d2_ok'];a=row['A_valid']
    row.update(beta_weighted=row['A_weight']/a if a>0 else None,
          b_star=1+(row['V_num_ok']+row['K_num_ok'])/d if d>0 else None,
          b_V=row['V_num_ok']/d if d>0 else None,b_K=row['K_num_ok']/d if d>0 else None)
    return row

@torch.inference_mode()
def collect(p,caps,plan,layout,packets,gains,*,codec,j,dest,archive_sha,histories,C=None,chunk=256):
    """One frozen page x GLOBAL layout. No score or generation reads.
    packets is {'00':default,'11':FIT,'G':K-only CONST}, optionally '10','01'.
    Each value is either (start, blocks), blocks or an index->(K,V) mapping.
    """
    t0=time.monotonic()
    path=Path(dest)
    assert path.suffix=='.npz' and not path.exists()
    assert len(caps)==len(histories)==2 and 0<=j<48
    assert codec in ('rot','rtn')
    m=p.model;tag=m.tag;assert tag in ('B','E','N','M','Q')
    if codec=='rtn':assert tag in 'BMQ' and C is not None
    gp,bits=_targets(plan,layout);uniform=layout in ('12','21')
    target=[s for i in gp for s in plan['groups'][i]]
    own=plan['owner'];rs=[i for i,s in enumerate(own)if s in target]
    assert own==m.rule['owner'] and set(rs).issubset(m.rule['full'])
    assert set(sum(plan['readers'],[]))==set(m.rule['full'])
    assert set(target).issubset(plan['glob'])and len(target)==len(set(target))
    assert all(set(rs).issubset(c)for c in caps)
    assert p.start==p.s+p.N and p.N>0 and p.s>=0
    assert all(isinstance(h,str)and h for h in [archive_sha,*histories])
    pack={key:_blocks(val,p)for key,val in packets.items()}
    hasG='G'in pack
    assert hasG==(codec=='rot'and(uniform or bits=='12'))
    assert set(pack).issubset(('00','11','G','01','10'))and {'00','11'}.issubset(pack)
    assert len(gains)==2
    kg,vg=map(float,gains)
    assert math.isfinite(kg)and math.isfinite(vg)and kg>0 and vg>0
    if codec=='rtn'and'C'in C:C=C['C']
    rules=_rules(hasG,codec=='rtn',uniform)
    checks=[];sites={};source=[];names=None
    reader_group=[next(i for i in gp if own[r]in plan['groups'][i])for r in rs]
    for s in target:
        full=p.full[s]
        x,y=pack['00'][s];u,v=pack['11'][s]
        if x.is_cuda:assert not torch.backends.cuda.matmul.allow_tf32
        for key,arr in pack.items():
            for side,a in enumerate(arr[s]):
                assert a.shape==full[side].shape and a.dtype==full[side].dtype==torch.bfloat16
                assert a.size(2)==p.start and a.size(0)==1
                checks.append((a[:,:,:p.s]==full[side][:,:,:p.s]).all())
                if key in ('10','01'):checks.append((a==pack['11'if key[side]=='1'else'00'][s][side]).all())
        if hasG:checks.append((pack['G'][s][1]==y).all())
        if kg==1.:checks.append((x==u).all())
        if vg==1.:checks.append((y==v).all())
        view=lambda a:a[0,:,p.s:p.start]
        kv=({'F':view(full[0]),'L':view(x),'P':view(u)},
            {'F':view(full[1]),'L':view(y),'P':view(v)})
        if hasG:kv[0]['G']=view(pack['G'][s][0])
        mu=[];shrink=[]
        for side,gain in enumerate((kg,vg)):
            o,h,r=[kv[side][key]for key in ('F','L','P')]
            center0=_center(o,h,codec)
            mu.append(center0)
            shrink.append(_row_reduce(_rowstats(o.double(),h.double(),r.double(),center0.double(),gain)))
        source.append(torch.stack(shrink))
        prefix=tuple(a[0,:,:p.s]for a in full)
        for layer in [q for q in rs if own[q]==s]:
            W=_matrix(m,layer)
            for turn,cap in enumerate(caps):
                q,k,w=cap[layer]
                h=k.size(1);H=q.size(1)
                assert h==x.size(1)and H%h==0
                off=torch.zeros((h,H//h),device=q.device,dtype=torch.float64)
                if codec=='rtn' and bits[0]=='1':
                    t=C[str(layer)]if str(layer)in C else C[layer]
                    off=torch.tensor(t,device=q.device,dtype=torch.bfloat16).double().reshape(h,1).expand(h,H//h)
                value,cols=_site((q,k,w),*kv,prefix,mu[1],vg,off,rules,W,chunk)
                if names is None:names=cols
                assert names==cols
                sites[turn,layer]=value
    assert torch.stack(checks).all().item(),'prefix, identity or off-target packet change'
    data=torch.stack([sites[q,r]for q in range(2)for r in rs]).view(2,len(rs),len(rules),H,len(names)).cpu().numpy()
    rows=torch.stack(source).cpu().numpy()
    assert np.isfinite(data).all() and np.isfinite(rows).all()
    label=[v[0]for v in rules]
    # Each active reader contributes once. Uniform-layout group-equal mean is separate.
    pooled=data.mean((0,1,3))
    page={name:_merge(v,names)for name,v in zip(label,pooled)}
    iso={key[4:]:r['E']for key,r in page.items()if key.startswith('ISO_')}
    audit={}
    algebra=['V_normal_eq','V_poly_check','V_inner_check','delta_check','beta_polar','beta_check','fp64_ratio']
    for col in algebra+['fp32_ratio','fp32_vs_fp64','QK_fp32_err']:
        a=data[...,names.index(col)]
        loc=np.unravel_index(a.argmax(),a.shape)
        audit[col]=dict(max=float(a[loc]),turn=int(loc[0]),reader=int(rs[loc[1]]),rule=label[loc[2]],head=int(loc[3]))
    meta=dict(version=1,cell=tag+'_'+codec,j=int(j),split='DEV2'if j<24 else'DEV1',scope='GLOBAL',
        layout=layout,bits=bits,groups=gp,readers=rs,owners=[own[r]for r in rs],reader_group=reader_group,
        sources=target,labels=label,rules=rules,gains=[kg,vg],heads=H,kv_heads=h,N=p.N,s=p.s,
        logical=p.start+getattr(p,'delta',0),history=list(histories),archive_sha=archive_sha,
        fields=names,row_fields=ROWFIELDS,row_summary=['mean','std','min','max'],audit=audit,
        empty_visual=0,empty_text=0,positions='two unpadded BF first predictions',projection_chunk=chunk)
    # Structured numeric evidence only. Parent job manages failure receipts and retries.
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    with tmp.open('xb')as f:
        np.savez_compressed(f,meta=np.array(json.dumps(meta,separators=(',',':'),allow_nan=False)),data=data,row_stats=rows)
        f.flush();os.fsync(f.fileno())
    if path.exists():raise FileExistsError(path)
    tmp.rename(path)
    bad={k:audit[k]for k in algebra if audit[k]['max']>1.e-10}
    assert not bad,('FP64 geometry identity',bad)
    assert audit['fp32_ratio']['max']<=1.,('FP32 joint/split',audit['fp32_ratio'])
    return dict(cell=meta['cell'],j=int(j),layout=layout,iso=iso,page=page,groups=gp,
        n=int(np.prod(data.shape[:-1])),audit=audit,archive_sha=archive_sha,
        sha=_sha(path),seconds=time.monotonic()-t0)

