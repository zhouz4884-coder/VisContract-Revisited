"""R11 §5.3. Single, unpadded, branch-local mixed reading. No files or scoring on import.
For Qwen, rawshift computes the uncompensated per-head SDPA. nshift always uses
Y_native + (Y_masked_shift - Y_masked_zero), preserving the kernel residual at every
position of every cell, including mixed cells. No i == j shortcut.
"""
from __future__ import annotations
import math
import time
from collections import defaultdict
import torch

import aa10 as base
import aa10_ops as op
import aa10_native as ns
import aa10_repair as repair

CELLS=repair.CELLS
ROUTES=('residual','nshift')
QROLES=tuple(repair.NAMES)+('ordinary0','ordinary1')+tuple('rawshift'+x for x in CELLS)
QFIELDS=('alpha_step','residual_increment','residual_write','shift_write','raw_write','bias_abs',
         'bias_round','split_shift','ratio','identity_ratio','native_split','masked_minus_native',
         'raw_vs_ideal','corrected_vs_raw','shift_vs_residual','joint_shift_error','mass_lse_offset_error')
AUDIT_KEYS=('q','k','v','attention','o_proj','post')
def qfields(name):
    if name[-2:] in CELLS:return name[:-2],int(name[-2]),int(name[-1])
    return name[:-1],int(name[-1]),int(name[-1])
def _qcheck(p,ls,ip):
    m=p.model;r=m.rule
    assert m.tag=='Q' and p.start==p.N+p.s and 0<p.s<p.start
    assert ls[0]==ip[0]==p.start
    assert r['owner']==r['full']==r['sources']['global']==list(range(28))
    assert r['heads']==4 and r['price']==[2048]*28 and r['query_heads']==28 and not r['sliding_window']
    assert len(ls[1])==len(ip[1])==28 and p.delta<=0 and p.start+p.delta>0
    checks=[]
    for i,((k,v),(a,b)) in enumerate(zip(ls[1],ip[1])):
        assert k.shape==v.shape==a.shape==b.shape==(1,4,p.start,128)
        assert k.dtype==a.dtype==v.dtype==b.dtype==torch.bfloat16
        checks.extend([(k[:,:,:p.s]==a[:,:,:p.s]).all(),(v==b).all(),
                       (p.full[i][0][:,:,:p.s]==k[:,:,:p.s]).all(),(p.full[i][1][:,:,:p.s]==v[:,:,:p.s]).all()])
    assert torch.stack(checks).all().item(),'Q endpoints vary outside visual K'

def _abs(x):return x.abs().amax()
def _diff(x):return x.abs().amax((0,2,3))
def _ratio(x,y):return _diff((x-y)/(op.ATOL+op.RTOL*y.abs()))
def _time():return time.monotonic()
def _diag4(native,mod,q,k,v,alt,s,e,mask,raw,kw,audit=False):
    """Native, explicit, and shifted paths start from the same branch state.
    Shapes [1,H,T,D] and additive, unpadded [1,1,T,total] causal mask.
    """
    assert q.size(0)==1 and q.size(1)%k.size(1)==0 and mask.size(-1)==k.size(2)
    assert 0<s<e<k.size(2) and not kw.get('softcap')and not kw.get('dropout')
    scale=kw['scaling'];txt=mask[:,:,:,e:]
    delta,sj,si,ideal,joint,ai,aj=repair._local(q,k,alt,v,txt,s,e,scale)
    nr=raw.transpose(1,2).float()
    first=nr+delta
    applied=first.to(raw.dtype).transpose(1,2).contiguous()
    # Fresh log-sum-exp calls in the second implementation, including on endpoints.
    on=q.new_ones((1,1,1,1),dtype=torch.float32)
    bias,offset,rounded=ns.modified_masks(q,k[:,:,s:e],alt,s,e,mask,scale,on,torch.bfloat16)
    ordinary=mask.expand(-1,q.size(1),-1,-1).contiguous()
    args=dict(kw);args.pop('is_causal',None)
    shifted=native(mod,q,k,v,bias,is_causal=False,**args)[0]
    zero=native(mod,q,k,v,ordinary,is_causal=False,**args)[0]
    offset_read=shifted.transpose(1,2).float();zero_read=zero.transpose(1,2).float()
    adopted=(nr+(offset_read-zero_read)).to(raw.dtype)
    offset_out=adopted.transpose(1,2).contiguous()
    corrected=adopted.float()
    # Averages and large-scale response are never used to waive local checks.
    z0=op.scores(q.float(),k[:,:,s:e].contiguous().float(),scale)
    zi=op.scores(q.float(),alt.contiguous().float(),scale)
    lse=(z0+offset.unsqueeze(-1)).logsumexp(-1)-zi.logsumexp(-1)
    maxerr=torch.stack([
       _diff(ai-aj),_diff(delta),_diff(first.to(raw.dtype).float()-nr),_diff(corrected-nr),_diff(offset_read-nr),
       _diff(offset.unsqueeze(-1)),_diff((offset-rounded).unsqueeze(-1)),
       _diff(si-ideal),_ratio(si,ideal),_ratio(first-(nr-sj),si),_diff(nr-sj),
       _diff(zero_read-nr),_diff(offset_read-ideal),_diff(corrected-offset_read),
       _diff(corrected-first.to(raw.dtype).float()),_diff(ideal-joint(offset.unsqueeze(-1))),
       _diff(lse[...,None])],-1)
    detail=None
    if audit:
        ki=torch.cat((k[:,:,:s],alt,k[:,:,e:]),2)
        ref=op.reference(q[:,:,-1:],k,ki,v,mask[:,:,-1:],s,e,scale)
        detail=torch.stack([_diff(x[:,:,-1:].double()-ref)for x in (si,ideal,first.to(raw.dtype),corrected,offset_read)],-1).float()
    return applied,offset_out,shifted,maxerr,detail

def _forward_probes(model,store):
    handles=[]
    def put(i,key):
        def keep(mod,inputs,output):
            z=output[0]if isinstance(output,tuple)else output
            if isinstance(z,torch.Tensor)and z.ndim==3:store[(i,key)]=z[0,-1].detach().clone()
        return keep
    for i,layer in enumerate(getattr(model.lm,'layers',())):
        handles.extend((layer.self_attn.o_proj.register_forward_hook(put(i,'o_proj')),
                        layer.register_forward_hook(put(i,'post'))))
    return handles

class _Q:
    def __init__(self,p,content,mass,route,audit=False,probe=False):
        self.p=p;self.m=p.model;self.route=route
        self.kv=content;self.alt=mass;self.arms=[0];self.audit=audit
        self.logs=[];self.measures=[];self.fp64=[];self.trace={};self.props={};self.handle=[]
        self.probe=probe

    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx
        assert i==self.seen;self.seen+=1
        assert not kw.get('sliding_window')and not kw.get('dropout')and not kw.get('softcap')
        assert math.isclose(kw['scaling'],128**-.5)
        assert q.size(1)==28 and k.size(1)==4 and q.size(3)==128
        e=self.p.start;s=self.p.s;T=q.size(2)
        if self.route=='ordinary':
            k=torch.cat((self.kv[i][0],k),2);v=torch.cat((self.kv[i][1],v),2)
            attention_mask=self.explicit
        assert k.size(-2)==v.size(-2)==e+self.history+T
        native=self.m.native_op;kwargs=dict(kw)
        if self.route=='ordinary':kwargs['is_causal']=False
        y,w=native(mod,q,k,v,attention_mask,**kwargs)
        if i not in self.props:
            self.props[i]=dict(owner=i,heads=28,kv_heads=4,dim=128,scale=float(kw['scaling']),
                         gqa=[j//7 for j in range(28)],softcap=kw.get('softcap'),sliding_window=kw.get('sliding_window'))
        self.props[i]['mask_one'if T==1 else'mask_prompt']=str(None if attention_mask is None else attention_mask.dtype)
        if self.trace_enabled:
            for label,t in [('q',q),('k',k),('v',v)]:
                self.layer_values[(i,label)]=t[0,:,-1].detach().clone()
            # Verify actual supplied attention visibility against the exact packet and causal mask.
            pre=(k[:,:,:e]==self.kv[i][0]).all()&(v[:,:,:e]==self.kv[i][1]).all()
            if attention_mask is None:vis=q.new_tensor(T==1,dtype=torch.bool)
            elif attention_mask.dtype==torch.bool:vis=(attention_mask==torch.isfinite(self.explicit)).all()
            else:
                m=attention_mask
                vis=torch.where(torch.isfinite(self.explicit),m==0,m<-1000).all()
            self.trace_checks.append(pre&vis)
        if self.route!='ordinary':
            a=self.alt[i][0][:,:,s:e]
            dy,shift,uncomp,mx,fp=_diag4(native,mod,q,k,v,a,s,e,self.explicit,y,kw,self.trace_enabled)
            self.measures.append(((self.phase,self.step,i),mx))
            if fp is not None:self.fp64.append(((self.phase,i),fp))
            if self.route=='residual':y=dy
            elif self.route in ('nshift','sham'):y=shift
            elif self.route=='rawshift':y=uncomp
            else:raise ValueError(self.route)
        if self.trace_enabled:self.layer_values[(i,'attention')]=y[0,-1].detach().clone()
        return y,w

    def forward(self,tokens,cache=None,history=0,last=1):
        import qq10
        m=self.m;p=self.p
        raw=self.route=='native';inject=self.route=='ordinary'
        assert tokens.size(0)==1 and last==1
        if cache is None:
            cache=m.tr.DynamicCache()
            if not inject:
                for i,(k,v)in enumerate(self.kv):cache.update(k,v,i)
                assert cache.get_seq_length()==p.start
        self.history=history;self.seen=0
        n=tokens.size(1);L=p.start+history+n
        qq10._length(p,n+history,1)
        pos=p.start+p.delta+history
        xyz=torch.arange(pos,pos+n,device=tokens.device).reshape(1,1,n).expand(3,1,-1)
        hfmask=None if inject else torch.ones((1,L),dtype=torch.long,device=tokens.device)
        self.explicit=torch.zeros((1,1,n,L),dtype=torch.bfloat16,device=tokens.device)
        if n>1:self.explicit[:,:,:,-n:]+=torch.full((n,n),-torch.inf,device=tokens.device).triu_(1)
        self.trace_enabled=self.audit and not self.step and self.phase in ('first','fixed')and not raw
        self.layer_values={};self.trace_checks=[]
        if self.trace_enabled:self.handle=_forward_probes(m,self.layer_values)
        reg=m.attention;assert reg['sdpa']is m.native_op
        if not raw:reg['sdpa']=self
        try:
            res=m.lm(input_ids=tokens,position_ids=xyz,attention_mask=hfmask,past_key_values=cache,use_cache=True,return_dict=True)
            z=m.net.lm_head(res.last_hidden_state[:,-1:]).float()
        finally:
            for handle in self.handle:handle.remove()
            self.handle=[]
            if not raw:reg['sdpa']=m.native_op
        if not raw:assert self.seen==28
        if self.trace_enabled:
            assert len(self.trace_checks)==28 and torch.stack(self.trace_checks).all().item(),'mask/prefix mismatch'
            self.trace[self.phase]=self.layer_values
        self.logs.append(z[0,0].detach().clone())
        return z,res.past_key_values

    def report(self):
        if not self.measures:return dict(reads=self.props,raw=True)
        values=torch.stack([x for _,x in self.measures])
        if not torch.isfinite(values).all().item():raise FloatingPointError('Qwen local error nonfinite')
        maxval=values.amax((0,1)).tolist()
        worst=values.amax(1).argmax(0).tolist()
        index=[i for i,((phase,step,_),_)in enumerate(self.measures)if not step and phase in ('first','fixed')]
        heads=values[index].cpu().tolist()
        detail=torch.stack([x for _,x in self.fp64]).cpu().tolist()if self.fp64 else []
        return dict(calls=len(self.measures),reads=self.props,maxima=dict(zip(QFIELDS,maxval)),
            worst_at={k:self.measures[v][0]for k,v in zip(QFIELDS,worst)},
            heads=[[self.measures[i][0],x]for i,x in zip(index,heads)],
            fp64=[[tag,x]for (tag,_),x in zip(self.fp64,detail)])

def _dec(q,p,x,generate,name):
    q.logs=[]
    res=base._decode(q,p,[x],name,generate)
    assert res['width']==len(x) and res['lengths']==[len(x)]
    return res,q.logs

def _qreference(p,x,y):
    t=_Q(p,p.full,p.full,'native')
    return [_dec(t,p,z,False,phase)[0]['z'][0]for z,phase in [(x,'first'),(y,'fixed')]]

def _cc(ans,raw,left,right):
    values={}
    for phase in raw[left]:
        a=ans[left]['sequence'][phase];b=ans[right]['sequence'][phase]
        same=phase!='own' or ans[left]['history']==ans[right]['history']
        ia=a['ids'];ib=b['ids'];n=min(len(ia),len(ib))
        fork=next((j for j in range(n)if ia[j]!=ib[j]),None)
        rec=dict(common_history=same,same_width=a['width']==b['width'],same_sequence=ia==ib,fork=fork)
        if fork is not None:
            rec.update(tokens=[ia[fork],ib[fork]],top2=[q['margins'][fork]for q in (a,b)])
        if same:
            take=n if fork is None else fork+1
            diff=torch.stack([(u-v).abs().max()for u,v in zip(raw[left][phase][:take],raw[right][phase][:take])])
            assert torch.isfinite(diff).all().item()
            rec.update(first_logit_max=float(diff[0]),common_max=float(diff.max()),logit_differences=diff.tolist())
        values[phase]=rec
    return values

def _trace_diff(a,b):
    out={}
    assert set(a)==set(b)
    for phase in a:
        x,y=a[phase],b[phase];assert set(x)==set(y)
        order=sorted(x,key=lambda k:(k[0],AUDIT_KEYS.index(k[1])))
        vals=torch.stack([(x[k].float()-y[k].float()).abs().max()for k in order]).tolist()
        assert all(math.isfinite(v)for v in vals)
        out[phase]=dict(maximum=max(vals),order=order,diffs=vals,
                        first_nonzero=next((k for k,v in zip(order,vals) if v!=0),None))
    return out

def _layout_q(p,row,x,y,teacher,probe,audit):
    ls,ip=row['ls'],row['ip']
    _qcheck(p,ls,ip)
    kv=(ls[1],ip[1]);answers={};raw={};roles={};traces={}
    for label in QROLES:
        route,i,j=qfields(label)
        ctrl=_Q(p,kv[j],kv[i],route,audit=audit,probe=probe)
        phases={};log={}
        for key,seq,generate in [('first',x,not probe),('fixed',y,False)]:
            phases[key],log[key]=_dec(ctrl,p,seq,generate,key)
        if not probe:
            own=p.seq(1,phases['first']['answers'][0]['text'])
            phases['own'],log['own']=_dec(ctrl,p,own,True,'own')
        answers.update(base._answers(p,[label],phases,teacher))
        roles[label]=ctrl.report()
        traces[label]=ctrl.trace;raw[label]=log
        del ctrl
    extra=[('native'+s,'ordinary'+s)for s in '01']
    extra.extend(('native'+s,'rawshift'+s+s)for s in '01')
    extra.extend(('nshift'+c,'rawshift'+c)for c in CELLS)
    compare={a+'__'+b:_cc(answers,raw,a,b)for a,b in list(repair.PAIRS)+extra}
    del raw
    valid=[v for v in roles.values()if 'maxima'in v]
    maxima={k:max(v['maxima'][k]for v in valid)for k in QFIELDS}
    control=[]
    for name,d in roles.items():
        route,i,j=qfields(name)
        # Classification only after every row was evaluated, never an endpoint bypass.
        if i!=j or route in ('native','ordinary','rawshift'):continue
        misses=[k for k in ('bias_abs','alpha_step','residual_increment','residual_write','shift_write') if d['maxima'][k]!=0.]
        if misses:control.append([name,misses])
    checks={}
    if audit:
        for name0,name1 in [('sham'+i,b+i+i)for b in ('residual','nshift','rawshift')for i in '01']:
            checks[name0+'__'+name1]=_trace_diff(traces[name0],traces[name1])
    return dict(names=list(QROLES),sources=list(range(28)),readers=list(range(28)),
                 answers=answers,compare=compare,diagnostics=dict(reads=roles['residual00']['reads'],
                    metrics=list(QFIELDS),fp64_columns=['split','shift','residual','corrected_shift','raw_shift'],
                    maxima=maxima,roles=roles,self_control_fail=control,layer_trace=checks,
                    local_ok=not control and maxima['ratio']<=1 and maxima['identity_ratio']<=1))

def _gemma_trace(p,row,orig):
    """Single-input QKV, mask and projection trace on both first and common contexts."""
    gs,ip=base._ok(p,row['ls'],row['ip'],'all')
    first,fixed=p.histories()
    traces={};maskrecord={};seen={}
    class Recorder(repair.Repair):
        def __call__(self,mod,q,k,v,attention_mask=None,**kw):
            i=self.page.model.layers.get(id(mod))
            y,w=super().__call__(mod,q,k,v,attention_mask,**kw)
            if i is None:return y,w
            current=traces[self.role][self.phase]
            for label,t in [('q',q),('k',k),('v',v)]:
                current[(i,label)]=t[0,:,-1].detach().clone()
            current[(i,'attention')]=y[0,-1].detach().clone()
            pk,pv=self.tables[self.page.model.rule['owner'][i]]
            assert k.shape[-2]==v.shape[-2]==q.shape[-2]
            tx=op.combine_mask(1,q.size(2),k.size(2),self.padmask,q.device,q.dtype)
            assert tx.size(-1)==q.size(2)and pk.size(2)==pv.size(2)==self.page.start
            rec=dict(q=list(q.shape),suffix=list(k.shape),prefix=list(pk.shape),owner=self.page.model.rule['owner'][i],
                     scale=float(kw['scaling']),causal='explicit triangle',s=self.page.s,N=self.page.N,
                     image_low=self.page.s,image_high=self.page.start,logical_start=self.page.start)
            if i not in maskrecord[self.phase]:maskrecord[self.phase][i]=rec
            assert rec==maskrecord[self.phase][i]
            seen[(self.role,self.phase)].append(torch.isfinite(tx[0,0,-1]).all() & (self.bias[rec['owner']]==0).all())
            return y,w
    for role in ('native0','native1','residual00','residual11','nshift00','nshift11'):
        idx=repair.NAMES.index(role)
        pk=ip if repair.CONTENT[idx]else row['ls']
        ctrl=base._replay(p,[pk])
        ctrl.__class__=type('R11Trace',(Recorder,ctrl.__class__),{})
        ctrl.initialize(p,gs,row['ls'],ip,[idx],orig,False);ctrl.role=role
        traces[role]={}
        for phase,seq in [('first',first),('fixed',fixed)]:
            cur={};traces[role][phase]=cur;seen[(role,phase)]=[];maskrecord.setdefault(phase,{})
            handles=_forward_probes(p.model,cur)
            try:base._decode(ctrl,p,[seq],phase,False)
            finally:
                for hh in handles:hh.remove()
        del ctrl
    assert all(len(r)==p.model.L and torch.stack(r).all().item()for r in seen.values())
    return dict(support=maskrecord,comparisons={'native'+v+'__'+k+v+v:_trace_diff(traces['native'+v],traces[k+v+v])
              for v in '01'for k in ROUTES})

@torch.inference_mode()
def run_page(p,packets,*,audit=False,probe=False,orig=None):
    """Input {'12':{'ls': (start,blocks), 'ip': (...)},'21':...}. Both compared within shape S=1."""
    if not __debug__:raise RuntimeError('Run without -O')
    if p.full[0][0].is_cuda:assert not torch.backends.cuda.matmul.allow_tf32
    assert set(packets)=={'12','21'} and p.model.tag in ('B','E','M','N','Q')
    for row in packets.values():assert set(row)=={'ls','ip'}
    x,y=p.histories();t=_time()
    if p.model.tag=='Q':
        teacher=_qreference(p,x,y)
        data=dict(version=1,scope='all',S=1,probe=bool(probe),audit=bool(audit),mask_dtype='bf16',
                  common=[base.ident(x),base.ident(y)],layouts={},
                  formula='Yj+(alpha_i-alpha_j)*(m_j-t); nshift=Yj+(SDPA_shift-SDPA_zero)',
                  rawshift='SDPA_shift without native mask residual, every cell rerun',
                  rope_delta=p.delta,physical=p.start,logical=p.start+p.delta,
                  mask_policy='native HF DynamicCache unpadded; ordinary uses explicit zero incremental mask')
        for label,row in packets.items():data['layouts'][label]=_layout_q(p,row,x,y,teacher,probe,audit)
    else:
        if orig is None:
            import engine4
            orig=engine4.ORIG
        # R10 constrains the layout dictionary to two historical key names only.
        # Supply current 12/21 bytes and immediately restore the actual R11 identifiers.
        remap={'12':'J','21':'F'}
        data=repair.run_page(p,{alias:packets[k]for k,alias in remap.items()},S=1,scope='all',probe=probe,audit=audit,orig=orig)
        data['layouts']={k:data['layouts'][alias]for k,alias in remap.items()}
        data['rope_delta']=0;data['physical']=p.start;data['logical']=p.start
        if audit:
            for label,row in packets.items():
                data['layouts'][label]['diagnostics']['projection_trace']=_gemma_trace(p,row,orig)
    data['model']=p.model.tag;data['wall_s']=_time()-t
    for r in data['layouts'].values():
        for ans in r['answers'].values():
            assert all(z['length']==z['width'] for z in ans['sequence'].values())
    return data
