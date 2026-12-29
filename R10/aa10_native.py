"""Independent native-ORIG head-mask replay. No endpoint bypass. No path or label discovery."""
import torch
import aa10 as a
import aa10_ops as op
NAMES='native0 native1 nshift00 nshift10 nshift01 nshift11 sham0 sham1'.split()
SHAPE=(0,1,0,0,1,1,0,1)
MASS=(0,1,0,1,0,1,0,1)
PAIRS=((0,2),(1,5),(0,6),(1,7),(6,2),(7,5))


def modified_masks(q,kj,ki,s,e,ordinary,scale,enabled,dtype):
    # Image set fixed by archive. Both keys use the exact same visibility and additive mask.
    assert ordinary.ndim==4 and q.size(0)==ordinary.size(0) and 0<s<e<=ordinary.size(-1)
    assert ordinary.size(1)in (1,q.size(1))
    if ordinary.dtype==torch.bool:
        ordinary=torch.zeros_like(ordinary,dtype=dtype).masked_fill_(~ordinary,-torch.inf)
    im=ordinary[:,:,:,s:e].float()
    Q=q.float()
    def lse(k):
        return op.scores(Q,k.float(),scale,im).logsumexp(-1,keepdim=True)
    A=lse(ki);B=lse(kj)
    good=torch.isfinite(A)&torch.isfinite(B)
    bias=torch.where(good,A-B,0.)*enabled
    applied=bias.to(dtype)
    # The addition is after any score nonlinearity. Finite offsets cannot restore -inf masks.
    mask=ordinary.expand(-1,q.size(1),-1,-1).to(dtype).contiguous().clone()
    mask[...,s:e]+=applied
    return mask,bias.squeeze(-1),applied.float().squeeze(-1)


class Native(a.Watch):
    def start_watch(self,p,gs,ls,ip,audit,dtype):
        self.init_watch(p,gs,ls,ip,False,audit)
        self.names=NAMES;self.pairs=PAIRS
        self.one=torch.tensor([x for x,y in PAIRS],device=self.device)
        self.two=torch.tensor([y for x,y in PAIRS],device=self.device)
        self.alt={i:torch.cat([(ip if x else ls)[1][i][0][:,:,p.s:p.start]for x in MASS],0)for i in gs}
        self.enabled=torch.tensor([0,0,1,1,1,1,0,0],device=self.device,dtype=torch.float32).view(8,1,1,1)
        self.dtype=dtype

    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        # Invoke the original R8 Replay first (all eight slots, [B,1,T,K] mask).
        y,w=super(a.Watch,self).__call__(mod,q,k,v,attention_mask,**kw)
        m=self.page.model;i=m.layers.get(id(mod))
        if i is None:return y,w
        owner=m.rule['owner'][i]
        if self.audit:
            for tag,x in [('q',q),('suffix_k',k),('suffix_v',v)]:self.track(i,tag,x)
        if owner not in self.gs:
            if self.audit:self.track(i,'attention',y)
            return y,w
        assert i in m.rule['full']and q.size(1)%k.size(1)==0
        assert not kw.get('dropout',0.)and not kw.get('softcap')
        scale=kw['scaling']
        s=self.page.s;e=self.page.start
        B,H,T,D=q.shape
        assert B==8
        if i not in self.info:
            self.info[i]=dict(owner=owner,scale=float(scale),softcap=kw.get('softcap'),
                   H=H,kv_heads=k.size(1),dim=D,mask_dtype=str(self.dtype),
                   gqa=[j*k.size(1)//H for j in range(H)],sdpa_kwargs=list(kw))
        pk,pv=self.tables[owner]
        K=torch.cat((pk,k),2)
        V=torch.cat((pv,v),2)
        ordinary=op.combine_mask(B,T,k.size(2),self.padmask,q.device,q.dtype)
        ordinary=torch.nn.functional.pad(ordinary,(e,0),value=0.)
        ordinary[:,:,:,:e]=self.bias[owner][:,None,None,:]
        mask,bias,rounded=modified_masks(q,pk[:,:,s:e],self.alt[owner],s,e,ordinary,scale,self.enabled,self.dtype)
        kw.pop('is_causal',None)
        shifted,_=self.orig(mod,q,K,V,mask,is_causal=False,**kw)
        # All four reconstructed cells AND both zero-bias shams use the same actual ORIG call.
        out=torch.cat((y[:2],shifted[2:]),0)
        valid=torch.arange(T,device=q.device)[None]+self.history>=self.padding[:,None]
        z=(shifted.float()-y.float()).abs().masked_fill_(~valid[:,:,None,None],0.)
        real=bias.abs().masked_fill(~valid[:,None,:],0.)
        cast=(rounded-bias).abs().masked_fill(~valid[:,None,:],0.)
        self.compact.append(((self.phase,self.step,i),torch.stack([
            real.amax(),cast.amax(),z[6:].amax(),z[0:2].amax(),torch.maximum(real[2].amax(),real[5].amax()),
            torch.maximum(z[2].amax(),z[5].amax())])))
        if self.step==0 and self.phase in ('first','fixed'):
            # Independent local control on all last valid heads; no output is sent to the decoder.
            last=q[:,:,-1:]
            Kmass=torch.cat((K[:,:,:s],self.alt[owner],K[:,:,e:]),2)
            base=ordinary[:,:,-1:]
            _,sp,sh,parts=op.four(last,K,Kmass,V,base,s,e,scale)
            ideal=op.scores(last.float(),K.float(),scale,mask[:,:,-1:].float())
            actual=op._mul(ideal.softmax(-1),V.float())
            fields=[bias[:,:,-1],rounded[:,:,-1],parts[3][:,:,-1],
                 (sh-sp).abs().amax((2,3)),((sh-sp).abs()/(op.ATOL+op.RTOL*sh.abs())).amax((2,3)),
                 (actual-sh).abs().amax((2,3)),(shifted[:,-1].float()-actual[:,:,0]).abs().amax(-1),
                 z.amax((1,3))]
            if self.audit:
                precise=op.reference(last,K,Kmass,V,base,s,e,scale)
                fields.append((sh-precise).abs().amax((2,3)).float())
            self.head.append(((self.phase,i),torch.stack(fields,-1)))
        if self.audit:self.track(i,'attention',out)
        return out,w

    def report(self,keep):
        base=super().report(keep)
        tags=['abs_offset','mask_rounding','sham_kernel','zero_mask_control','self_offset','self_kernel']
        q=torch.stack([x for _,x in self.compact])
        heads=torch.stack([x for _,x in self.head])
        high=q.amax(0).tolist()
        base.update(maxima=dict(zip(tags,high)),worst_at={k:self.compact[j][0]for k,j in zip(tags,q.argmax(0).tolist())},
            local_ok=high[4]==0 and float(heads[...,4].amax())<=1,
            native_zero_exact=(high[2]==high[3]==high[5]==0.),
            head_columns=['offset','rounded_offset','alpha','split_shift','tolerance_ratio','applied_vs_ideal',
                          'ORIG_vs_applied','ORIG_delta']+(['FP64_shift']if self.audit else []))
        return base


@torch.inference_mode()
def run_page(p,packets,*,scope='all',probe=False,audit=False,mask_dtype='fp32',orig=None):
    """Optional additional diagnostic; no change to the two AA10 primary implementations."""
    if orig is None:
        import engine4
        orig=engine4.ORIG
    assert mask_dtype in ('bf16','fp32') and packets
    if p.full[0][0].is_cuda:assert not torch.backends.cuda.matmul.allow_tf32
    dtype={'bf16':torch.bfloat16,'fp32':torch.float32}[mask_dtype]
    x,y=p.histories();teacher=a._teacher(p,x,y,len(NAMES))
    ret=dict(version=1,scope=scope,probe=probe,audit=audit,mask_dtype=mask_dtype,
             common=[a.ident(x),a.ident(y)],layouts={})
    for key,row in packets.items():
        ls=row['ls'];gs,ip=a._ok(p,ls,row['ip'],scope)
        ctrl=a._replay(p,[ip if j else ls for j in SHAPE])
        ctrl.__class__=type('NativeShiftReplay',(Native,ctrl.__class__),{})
        ctrl.start_watch(p,gs,ls,ip,audit,dtype)
        ctrl.orig=orig
        z=a._run(p,ctrl,NAMES,x,y,probe,teacher)
        z['sources']=gs;z['readers']=[i for i,v in enumerate(p.model.rule['owner'])if v in gs]
        ret['layouts'][key]=z
    return ret

