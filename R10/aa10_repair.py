"""R10 A2 additive-residual and native-mask repair, diagnostic only.
No data loading, filesystem operations, labels or external activation donor.
The original split, shift, and native runs must remain separate.
"""
from __future__ import annotations
import torch
import aa10 as base
import aa10_ops as op
import aa10_native as ns

CELLS=('00','10','01','11')
NAMES=('native0','native1','sham0','sham1')+tuple(x+c for x in ('residual','nshift')for c in CELLS)
MASS=(0,1,0,1,0,1,0,1,0,1,0,1)
CONTENT=(0,1,0,1,0,0,1,1,0,0,1,1)
ROUTES=('native',)*2+('sham',)*2+('residual',)*4+('nshift',)*4
PAIRS=[(a+side,b+side+side)for side in '01'for a in ('native','sham')for b in ('residual','nshift')]
PAIRS+=[('native'+v,'sham'+v)for v in '01']
PAIRS+=[('residual'+v,'nshift'+v)for v in CELLS]
FIELDS=('delta_alpha','residual_step','residual_cast','nshift_step','bias','bias_round',
        'split_shift','ratio','residual_identity','native_split_base',
        'residual_native_shift','shift_applied','native_shift_applied','nshift_zero_action',
        'identity_ratio','requested_heads','residual_written_heads','nshift_written_heads','valid_heads')


def _local(q,k0,ki,V,txt_mask,s,e,scale,compute_dtype=torch.float32):
    """Two true visual K versions, same V and branch state. Shapes [B,H,T,D].
    k0 is the actual K_j of this arm including its prefix and text suffix.
    ki contains K_i over the visual positions only. No test of i==j occurs here.
    """
    x=q.to(compute_dtype)
    k0=k0.to(compute_dtype);ki=ki.to(compute_dtype)
    v=V.to(compute_dtype)
    ik=k0[:,:,s:e].contiguous();iv=v[:,:,s:e]
    tk=torch.cat((k0[:,:,:s],k0[:,:,e:]),2)
    tv=torch.cat((v[:,:,:s],v[:,:,e:]),2)
    tmask=torch.nn.functional.pad(txt_mask,(s,0),value=0.)
    # Same support, shapes, precision, masks and order for A_i and A_j.
    z_j=op.scores(x,ik,scale)
    z_i=op.scores(x,ki.contiguous(),scale)
    tx=op.scores(x,tk,scale,tmask)
    Aj=z_j.logsumexp(-1,keepdim=True)
    Ai=z_i.logsumexp(-1,keepdim=True)
    T=tx.logsumexp(-1,keepdim=True)
    m=op._mul(z_j.softmax(-1),iv)
    t=op._mul(tx.softmax(-1),tv)
    aj=(Aj-T).sigmoid()
    ai=(Ai-T).sigmoid()
    split_j=aj*m+(1.-aj)*t
    split_i=ai*m+(1.-ai)*t
    diff=(ai-aj)*(m-t)
    def joint(bias):
        z=torch.cat((tx[...,:s],z_j+bias,tx[...,s:]),-1)
        return op._mul(z.softmax(-1),v)
    return diff,split_j,split_i,joint(Ai-Aj),joint,ai,aj


def _measure(valid,values):
    return torch.stack([v.masked_fill(~valid[:,None,:],0.).amax(-1)for v in values],-1)


def _head(t):
    return t.abs().amax(-1)


def interventions(orig,mod,q,kj,ki,V,txt_mask,prefix_bias,s,e,scale,y,kw,enabled,
                  valid,fp64=False,mask_dtype=torch.bfloat16):
    """Compute two complete candidate outputs for every supplied row, before choosing a route."""
    delta,sj,si,ideal,joint,ai,aj=_local(q,kj,ki,V,txt_mask,s,e,scale)
    baseline=y.transpose(1,2).float()
    before=baseline+delta
    repaired=before.to(y.dtype)
    raw_residual=baseline-sj
    # Independent path calculates LSE from K_i and K_j anew, then invokes R8 ORIG.
    mask=torch.nn.functional.pad(txt_mask,(e,0),value=0.)
    mask[:,:,:,:e]=prefix_bias[:,None,None,:]
    shifted_mask,bias,rounded=ns.modified_masks(q,kj[:,:,s:e],ki,s,e,mask,scale,enabled,mask_dtype)
    call_kw=dict(kw)
    call_kw.pop('is_causal',None)
    shifted,_=orig(mod,q,kj,V,shifted_mask,is_causal=False,**call_kw)
    sh=shifted.transpose(1,2).float()
    applied=joint(rounded[...,None])
    # Mask order and FP32 reduction are separated from casting and the native kernel residual.
    ratio=_head((si-ideal)/(op.ATOL+op.RTOL*ideal.abs()))
    gap=_head(si-ideal)
    step=_head(delta)
    written=_head(repaired.float()-baseline)
    mask_step=_head(sh-baseline)
    measure=_measure(valid,[_head(ai-aj),step,written,mask_step,bias.abs(),(rounded-bias).abs(),
            gap,ratio,_head(before-si-raw_residual),_head(raw_residual),
            _head(repaired.float()-sh),_head(applied-ideal),_head(sh-applied),
            torch.where(rounded==0.,mask_step,0.),
            _head((before-si-raw_residual)/(op.ATOL+op.RTOL*si.abs()))])
    counts=torch.stack([(t.ne(0)&valid[:,None,:]).sum(-1)for t in
                      (step,written,mask_step,torch.ones_like(step))],-1).float()
    measure=torch.cat((measure,counts),-1)
    extra=None
    if fp64:
        km=torch.cat((kj[:,:,:s],ki,kj[:,:,e:]),2)
        ref=op.reference(q[:,:,-1:],kj,km,V,mask[:,:,-1:],s,e,scale)
        extra=torch.stack([_head(t[:,:,-1:].double()-ref).squeeze(-1)
                          for t in (si,ideal,repaired,sh)],-1).float()
    return repaired.transpose(1,2).contiguous(),shifted,measure,extra


class Repair:
    def initialize(self,p,gs,ls,ip,roles,orig,audit):
        self.page=p;self.gs=gs;self.roles=roles;self.orig=orig;self.audit=audit
        self.metrics=[];self.check64=[];self.routes={}
        assert torch.stack([self.bias[s].abs().amax() for s in gs]).amax().item()==0.,'all visual rows required'
        self.logs=[]
        dev=p.full[0][0].device
        # Only the two explicitly designated shams receive a forced zero bias.
        # Every actual ij row, including 00/11, applies its unmodified computed offset.
        self.enabled=torch.tensor([float(ROUTES[r]!='sham')for r in roles],device=dev).view(-1,1,1,1)
        self.alternate={s:torch.cat([(ip if MASS[r]else ls)[1][s][0][:,:,p.s:p.start]for r in roles],0)
                        for s in gs}
        self.index_res=torch.tensor([ROUTES[r]=='residual'for r in roles],device=dev).view(-1,1,1,1)
        self.index_shift=torch.tensor([ROUTES[r] in ('nshift','sham')for r in roles],device=dev).view(-1,1,1,1)

    def forward(self,tokens,cache=None,history=0,last=1):
        z,past=super().forward(tokens,cache,history)
        self.logs.append(z[:,0].detach().float().clone())
        return z,past

    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        # This is the unmodified native R8 response for K_j in every slot.
        y,w=super().__call__(mod,q,k,v,attention_mask,**kw)
        m=self.page.model
        i=m.layers.get(id(mod))
        if i is None:return y,w
        owner=m.rule['owner'][i]
        if owner not in self.gs:return y,w
        assert i in m.rule['full'] and not kw.get('dropout',0.)and not kw.get('softcap')
        scale=kw['scaling']
        b,h,T,d=q.shape
        assert h%k.size(1)==0 and b==len(self.roles)and k.size(2)==self.history+T
        if i not in self.routes:
            self.routes[i]=dict(owner=owner,scale=float(scale),heads=h,kv_heads=k.size(1),dim=d,
              gqa=[x*k.size(1)//h for x in range(h)],softcap=kw.get('softcap'),mask='bf16')
        pk,pv=self.tables[owner]
        s=self.page.s;e=self.page.start
        assert pk.size(2)==e
        kj=torch.cat((pk,k),2)
        V=torch.cat((pv,v),2)
        txt_mask=op.combine_mask(b,T,k.size(2),self.padmask,q.device,q.dtype)
        valid=self.history+torch.arange(T,device=q.device)[None]>=self.padding[:,None]
        capture=self.audit and self.phase in ('first','fixed')and self.step==0
        recovered,shifted,metrics,ref=interventions(self.orig,mod,q,kj,self.alternate[owner],V,
            txt_mask,self.bias[owner],s,e,scale,y,kw,self.enabled,valid,capture)
        # Select by implementation only, AFTER both formulae have run on every row.
        out=torch.where(self.index_res,recovered,torch.where(self.index_shift,shifted,y))
        self.metrics.append(((self.phase,self.step,i),metrics))
        if ref is not None:self.check64.append(((self.phase,i),ref))
        return out,w


def _summarize(ctrl,phases):
    rows=ctrl.metrics;roles=list(ctrl.roles)
    assert rows and set(ctrl.routes)=={i for i,x in enumerate(ctrl.page.model.rule['owner'])if x in ctrl.gs}
    masks=[]
    for (phase,step,_),values in rows:
        flags=[step<len(base._valid_ids(phases[phase],j,ctrl.page.model.ends))for j in range(len(roles))]
        masks.append(flags)
    mat=torch.stack([v for _,v in rows])
    live=torch.tensor(masks,dtype=torch.bool,device=mat.device)
    mat.masked_fill_(~live[:,:,None,None],0.)
    assert mat.size(-1)==len(FIELDS)and torch.isfinite(mat).all().item()
    def reduce(x):
        top=x[...,:-4].amax((0,2))
        counts=x[...,-4:].sum((0,2))
        return torch.cat([top,counts],-1).tolist()
    maxima=reduce(mat)
    bads=mat[...,FIELDS.index('ratio')].amax(-1)
    worst=bads.argmax(0).tolist()
    now=[r for r,((phase,step,i),_)in enumerate(rows)if phase in ('first','fixed')and not step]
    query_heads=mat[now].tolist()
    checks=ctrl.check64
    if checks:
        detail=torch.stack([z for _,z in checks])
        assert torch.isfinite(detail).all().item()
        ref=detail.tolist()
    detail={}
    for j,r in enumerate(roles):
        summ=dict(zip(FIELDS,maxima[j]))
        is_control=CONTENT[r]==MASS[r]
        exact=summ['residual_step']==0 and summ['bias']==0 and summ['residual_cast']==0 and summ['nshift_step']==0
        evidence=dict(maxima=summ,worst_at=rows[worst[j]][0],calls=sum(int(z[j])for z in masks),
            self_control=exact if is_control else None,
            heads=[[rows[t][0],x[j]]for t,x in zip(now,query_heads)],
            fp64=[[k,x[j]]for (k,_),x in zip(checks,ref)]if checks else [])
        if ctrl.audit:
            evidence['steps']=[[rows[t][0],x]for t,x in enumerate(mat[:,j].amax(1).tolist())if masks[t][j]]
        detail[NAMES[r]]=evidence
    return detail


def _group(p,gs,ls,ip,roles,x,y,probe,teacher,orig,audit):
    packets=[ip if CONTENT[r]else ls for r in roles]
    ctrl=base._replay(p,packets)
    ctrl.__class__=type('GemmaRepairReplay',(Repair,ctrl.__class__),{})
    ctrl.initialize(p,gs,ls,ip,roles,orig,audit)
    n=len(roles);labels=[NAMES[i]for i in roles]
    phases={};raw={}
    def run(phase,seqs,generate):
        if n==1:assert len(seqs)==1
        ctrl.logs=[]
        detail=base._decode(ctrl,p,seqs,phase,generate)
        if n==1:assert detail['width']==detail['lengths'][0]
        phases[phase]=detail
        raw[phase]=ctrl.logs
    run('first',[x]*n,not probe)
    run('fixed',[y]*n,False)
    if not probe:
        run('own',[p.seq(1,q['text'])for q in phases['first']['answers']],True)
    names=base._answers(p,labels,phases,teacher)
    # Retain raw logits only in memory until paired differences have been evaluated.
    logs={key:{t:[v[j]for v in vals]for t,vals in raw.items()}for j,key in enumerate(labels)}
    return names,logs,_summarize(ctrl,phases),ctrl.routes


def _compare(answers,raw,probe):
    comparisons={}
    for left,right in PAIRS:
        a,b=answers[left],answers[right]
        out={}
        for phase in (('first','fixed')if probe else ('first','fixed','own')):
            l,r=a['sequence'][phase],b['sequence'][phase]
            same_input=phase!='own'or a['history']==b['history']
            n=min(len(l['ids']),len(r['ids']))
            fork=next((j for j in range(n)if l['ids'][j]!=r['ids'][j]),None)
            common_len=n if fork is None else fork+1
            record=dict(common_history=same_input,same_width=l['width']==r['width'],
                        same_sequence=l['ids']==r['ids'],fork=fork)
            if fork is not None:
                record.update(top2=[q['margins'][fork]for q in (l,r)],tokens=[q['ids'][fork]for q in (l,r)])
            if same_input:
                peaks=torch.stack([(raw[left][phase][j]-raw[right][phase][j]).abs().amax()
                                   for j in range(common_len)])
                assert torch.isfinite(peaks).all().item()
                values=peaks.tolist()
                record.update(first_logit_max=values[0],common_max=max(values),logit_differences=values)
            out[phase]=record
        comparisons[left+'__'+right]=out
    return comparisons


def _run_layout(p,gs,ls,ip,S,x,y,probe,teacher,orig,audit):
    ans={};raw={};evidence={};read=None
    for start in range(0,len(NAMES),S):
        a,r,t,m=_group(p,gs,ls,ip,range(start,start+S),x,y,probe,teacher,orig,audit)
        ans.update(a);raw.update(r);evidence.update(t)
        if read is None:read=m
        else:assert read==m
    compare=_compare(ans,raw,probe)
    del raw
    maxima={k:max(w['maxima'][k]for w in evidence.values())for k in FIELDS[:-4]}
    control=[k for k,v in evidence.items()if v['self_control']is False]
    out=dict(names=list(NAMES),sources=list(gs),readers=sorted(read),answers=ans,compare=compare,
            diagnostics=dict(reads=read,metrics=list(FIELDS),fp64_columns=['split','shift','residual','native_mask'],
                    roles=evidence,maxima=maxima,self_control_fail=control,
                    local_ok=not control and maxima['ratio']<=1 and maxima['identity_ratio']<=1))
    if audit:
        # Genuine native controls, outside the new callback. Preserve the same batch layout.
        off={}
        for start in ((0,1)if S==1 else (0,)):
            ix=list(range(start,start+S))
            ctrl=base._replay(p,[ip if CONTENT[r]else ls for r in ix])
            shut=base._run(p,ctrl,[NAMES[r]for r in ix],x,y,probe,teacher)['answers']
            for name in ('native0','native1'):
                if name not in shut:continue
                l,r=ans[name],shut[name]
                off[name]=dict(kl_max=max(abs(a-b)for a,b in zip(l['kl'],r['kl'])),
                    first=l['sequence']['first']==r['sequence']['first'],fixed=l['sequence']['fixed']==r['sequence']['fixed'],
                    own=probe or l['sequence']['own']==r['sequence']['own'],
                    same_width=probe or l['sequence']['own']['width']==r['sequence']['own']['width'])
        out['nohook']=off
    return out


@torch.inference_mode()
def run_page(p,packets,*,S=1,scope='all',probe=False,audit=False,orig=None):
    """Independent diagnostic. S=1 gives no padding on any generated or teacher input.
    S=12 runs native pair, zero-mask controls and both four-cell experiments together.
    No arm is inferred from an existing endpoint. Every cell starts a fresh cache.
    """
    if not __debug__:raise RuntimeError("Assertions required")
    if orig is None:
        import engine4
        orig=engine4.ORIG
    assert type(S)is int and S in (1,12)
    assert packets and set(packets)<=set(('J','F'))
    assert scope in ('all','private')
    if p.full[0][0].is_cuda:assert not torch.backends.cuda.matmul.allow_tf32
    x,y=p.histories()
    teacher=base._teacher(p,x,y,S)
    # O(12 * max_decode_length * vocab) temporary FP32 logits; release at each layout.
    # Inference mode stores no backward graph.
    result=dict(version=1,scope=scope,S=S,probe=probe,audit=audit,mask_dtype='bf16',layouts={},
                common=[base.ident(x),base.ident(y)],formula='Yj+(alpha_i-alpha_j)*(m_j-t)')
    for label,pk in packets.items():
        ls=pk['ls'];gs,ip=base._ok(p,ls,pk['ip'],scope)
        result['layouts'][label]=_run_layout(p,gs,ls,ip,S,x,y,probe,teacher,orig,audit)
    return result

