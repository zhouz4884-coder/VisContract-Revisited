"""Arm interventions. Never replace stored K/V in-place. Shape is strictly one unpadded sequence."""
import torch,math
from types import SimpleNamespace
import read11 as kernel
import qcenter11b as center
import aa10_ops as ops
from guard12 import key
base_apply=kernel.apply
now=None
FIELDS=['bias','bias_round','alpha','res_write','shift_write','route_gap','masked_raw','fp32_ratio','identity_ratio','fp32_gap','native_gap','visibility','literal_lse','stable_lse']
def make(p,owners,donor,impl,panel,bank,token):
    state=SimpleNamespace(p=p,owners=owners,donor=donor,impl=impl,panel=panel,packs=bank,
                   target={r:p.model.rule['owner'][r]for r in p.model.rule['full'] if p.model.rule['owner'][r]in owners},
                   stats=[],audit=[],seen=[],units=[],counts=[],control=p.j in (0,24,1,25),token=token)
    assert state.target
    return state
def dot(a,b):return (a*b).sum(-1,keepdim=True)
def project(base,orig,mod,q,K,V,mask,kw,omit,owner,arm):
    s,e=arm.p.s,arm.p.start
    T=mask[...,e:];scale=kw['scaling']
    def k(typ):return arm.packs[typ][owner][0][:,:,s:e]
    # All non-visual keys and the target values come from the same BF16 branch.
    def target(typ):
        z=torch.cat([K[:,:,:s],k(typ),K[:,:,e:]],2)
        raw=orig(mod,q,z,V,None if omit else mask.expand(-1,q.size(1),-1,-1).contiguous(),is_causal=False,**kw)[0]
        return raw.transpose(1,2).float()
    bf=base.transpose(1,2).float();lo=target('L');hi=target('G')
    zj,_,tx,f,tv=center.components(q,K,k('B'),V,T,s,e,scale)
    t=center.tile_mul(tx.softmax(-1),tv)
    aa=center.contrast(center.parts(zj),center.parts(tx)).sigmoid()
    u=aa*(center.tile_mul(zj.softmax(-1),f[:,:,s:e])-t)
    norm=dot(u,u);active=norm>1e-12
    def parallel(x):return torch.where(active,u*(dot(u,x)/norm.clamp_min(1.e-30)),0.)
    err={'L':lo-bf,'G':hi-bf};vec={'L':lo,'G':hi}
    lab=arm.donor
    if lab[0]in 'po':
        dx=err[lab[1]];a=parallel(dx);b=dx-a
        an=dot(a,a).sqrt();bn=dot(b,b).sqrt();mn=torch.minimum(an,bn)
        den=an if lab[0]=='p'else bn
        adj=torch.where(den>0,(a if lab[0]=='p'else b)*(mn/den.clamp_min(1e-30)),0.)
        output=bf+adj
        arm.counts.append(torch.stack([(an>0).sum(),(bn>0).sum(),(mn>0).sum(),mn.new_tensor(mn.numel()),mn.double().square().sum(),dot(adj.double(),adj.double()).sum(),(norm<=1e-12).sum()]))
    else:
        y0=vec[lab[0]];y1=vec[lab[1]]
        output=y1+parallel(y0-y1)
        if lab[0]==lab[1]:arm.units.append((output-y1).abs().amax())
    return output.to(q.dtype).transpose(1,2).contiguous()
def apply(cn,orig,mod,i,q,K,V,mask,kw,omit):
    arm=now
    if arm is None or i not in arm.target:return base_apply(cn,orig,mod,i,q,K,V,mask,kw,omit)
    assert q.size(0)==1 and q.dtype==torch.bfloat16 and not kw.get('softcap') and not kw.get('dropout',0)
    assert i in cn.per and i not in cn.donor
    s,e=cn.s,cn.cut;owner=arm.target[i];scale=kw['scaling']
    tick=len(arm.seen);arm.seen.append(i)
    assert tick%len(arm.target)==list(arm.target).index(i)
    if arm.panel=='S':
        choice=arm.donor[list(arm.target).index(i)]
        ki=arm.packs['LG'[int(choice)]][owner][0][:,:,s:e]
        if arm.impl=='switch':
            z=torch.cat((K[:,:,:s],ki,K[:,:,e:]),2)
        else:
            z=K.clone();z[:,:,s:e].copy_(ki)
        return base_apply(cn,orig,mod,i,q,z,V,mask,kw,omit)
    y,w=base_apply(cn,orig,mod,i,q,K,V,mask,kw,omit)
    if arm.panel=='D':
        return project(y,orig,mod,q,K,V,mask,kw,omit,owner,arm),w
    alt=arm.packs[arm.donor[0]][owner][0][:,:,s:e]
    assert alt.shape==K[:,:,s:e].shape and q.shape[1]%K.shape[1]==0
    txt=mask[...,e:]
    nr=y.transpose(1,2).float()
    # Direct residual uses a separate split-softmax; shift has its own LSE and joint kernel.
    delta,sj,si,joint,ai,aj=center.local(q,K,alt,V,txt,s,e,scale)
    res=(nr+delta).to(q.dtype).transpose(1,2).contiguous()
    bias,off,rounded=center.shifted(q,K,alt,s,e,mask,scale)
    exact=orig(mod,q,K,V,bias,is_causal=False,**kw)[0]
    if omit:
        zero=orig(mod,q,K,V,torch.zeros_like(bias),is_causal=False,**kw)[0]
        shifted=(y.float()+(exact.float()-zero.float())).to(y.dtype)
    else:shifted=exact
    def mx(v):return v.abs().amax()
    def frac(v,t):return mx((v-t)/(1.e-5+1.e-4*t.abs()))
    # The historical ORACLE used q*scale before QK and a literal LSE difference.
    if arm.donor[0]=='B':
        B,H,L,d=q.shape;h=K.size(1);v=q.reshape(B,h,L*(H//h),d).float()*scale
        literal=((v@alt.float().transpose(-1,-2)).logsumexp(-1)-(v@K[:,:,s:e].float().transpose(-1,-2)).logsumexp(-1)).view(B,H,L)
        ll=mx(literal-off);rr=mx(literal.bfloat16().float()-rounded)
    else:ll=rr=off.new_zeros(())
    arm.stats.append(torch.stack([mx(off),mx(off-rounded),mx(ai-aj),mx(res.float()-y.float()),mx(shifted.float()-y.float()),mx(shifted.float()-res.float()),mx(shifted.float()-exact.float()),
                frac(si,joint),frac(nr+delta-(nr-sj),si),mx(si-joint),mx(nr-sj),mx(mask[...,s:e]),ll,rr]))
    if arm.control and (tick<len(arm.target) or (q.size(-2)>1 and tick>=len(arm.target))):
        ki=torch.cat((K[:,:,:s],alt,K[:,:,e:]),dim=2)
        ref=ops.reference(q[:,:,-1:],K,ki,V,mask[:,:,-1:],s,e,scale)
        _,_,a,b,_,_=center.local(q[:,:,-1:],K,alt,V,txt[:,:,-1:],s,e,scale,torch.float64)
        arm.audit.append(torch.stack([mx(a-ref),mx(b-ref),mx(ref),mx(si[:,:,-1:].double()-ref),mx(joint[:,:,-1:].double()-ref)]))
    return {'res':res,'shift':shifted,'raw':exact}[arm.impl],w
kernel.apply=apply
def finish(arm,n):
    indices=list(arm.target)
    assert arm.seen==indices*n,(arm.token,len(arm.seen),n,indices)
    out=dict(readers=indices,calls=len(arm.seen))
    if arm.stats:
        z=torch.stack(arm.stats);assert torch.isfinite(z).all(),arm.token
        m=z.max(0).values.tolist();out['max']=dict(zip(FIELDS,m))
        out['worst']=[(k//len(indices),indices[k%len(indices)])for k in z.argmax(0).tolist()]
        if arm.donor in ('LL','GG')and arm.impl!='raw':assert max(m[:6])==0,(arm.token,'inactive',m)
        assert m[11]==0 and max(m[7:9])<=1.,(arm.token,'fp32',m,out['worst'])
    if arm.audit:
        z=torch.stack(arm.audit);ab=z.amax(0);out['fp64']=ab.tolist()
        assert (z[:,:2]<=1.e-10*(1.+z[:,2:3])).all(),(arm.token,'fp64',ab)
    if arm.units:assert torch.stack(arm.units).max()==0
    if arm.counts:out['scaled']=torch.stack(arm.counts).double().sum(0).tolist()
    return out
