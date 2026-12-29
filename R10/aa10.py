"""R10 Gemma A1/A2 replay. Inputs are in-memory packets from the authorized runner.
No discovery, data loading, output writing, reference answers or scoring in this module.
"""
import hashlib,json,torch
import aa10_ops as ops
if not __debug__:raise RuntimeError("Assertions must remain enabled")

def ident(z):
    return hashlib.sha256(json.dumps(z,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def _ok(p,ls,ip,scope):
    m=p.model;v=m.rule;owner=v['owner']
    assert m.tag in ('B','E','N','M')and p.s>0 and p.s+p.N==p.start
    G=list(v['sources']['global'])
    assert sorted(set(owner[i] for i in v['full']))==G
    assert ls[0]==ip[0]==p.start and len(ls[1])==len(ip[1])==len(v['price'])
    assert scope in ('all','private')
    gs=G if scope=='all'else G[:-1]
    assert gs and all(owner.count(g)==1 for g in G[:-1])
    chosen=[]
    checks=[]
    for j,(a,b)in enumerate(zip(ls[1],ip[1])):
        K,V=a;X,Y=b
        assert K.shape==V.shape==X.shape==Y.shape and K.size(0)==1 and K.size(2)==p.start
        assert K.size(1)==v['heads']and 4*K.size(1)*K.size(-1)==v['price'][j]
        assert K.dtype==V.dtype==X.dtype==Y.dtype==p.full[j][0].dtype
        checks.extend([(K[:,:,:p.s]==X[:,:,:p.s]).all(),(V==Y).all(),
                       (K[:,:,:p.s]==p.full[j][0][:,:,:p.s]).all(),(V[:,:,:p.s]==p.full[j][1][:,:,:p.s]).all()])
        if j not in G:checks.append((K==X).all())
        chosen.append(b if j in gs else a)
    assert torch.stack(checks).all().item(),"endpoints differ beyond global visual K"
    return gs,(p.start,chosen)


def _err(x,y,valid):
    d=(x-y).abs()
    d.masked_fill_(~valid[:,None,:,None],0.)
    bad=d/(ops.ATOL+ops.RTOL*y.abs())
    return d.amax((2,3)),bad.amax((2,3))


class Watch:
    """Mixin on a single R8 Replay instance. No change to the model or to native packets."""
    def init_watch(self,p,gs,ls,ip,old,audit):
        self.page=p;self.gs=gs;self.old=old;self.audit=audit
        self.names=ops.OLD if old else ops.NAMES
        self.pairs=ops.OLD_PAIRS if old else ops.PAIRS
        self.compact=[];self.head=[];self.path=[];self.info={};self.handles=[]
        self.ls=ls[1];self.ip=ip[1]
        self.alt={i:torch.cat([(ip if x else ls)[1][i][0]for x in ops.MASS],0)for i in gs}if not old else {}
        self.device=p.full[0][0].device
        self.one=torch.tensor([i for i,j in self.pairs],device=self.device)
        self.two=torch.tensor([j for i,j in self.pairs],device=self.device)
        self.paths=[]
        if audit:
            def hook(i,desc):
                def cb(mod,inputs,out):
                    row=out[0]if isinstance(out,(list,tuple))else out
                    if isinstance(row,torch.Tensor):
                        if row.ndim==4 and row.shape[1]==len(self.names):row=row.transpose(0,1)
                        if row.ndim>=2 and row.shape[0]==len(self.names):self.track(i,desc,row)
                return cb
            for i,block in enumerate(p.model.lm.layers):
                att=block.self_attn
                for obj,desc in ((getattr(att,'o_proj',None),'o_proj'),(block,'layer')):
                    if obj is not None:self.handles.append(obj.register_forward_hook(hook(i,desc)))
            for label,mod in [('model',p.model.net),('lm',p.model.lm),('block',p.model.lm.layers[0]),
                              ('attention',p.model.lm.layers[0].self_attn)]:
                code=getattr(mod.forward,'__code__',None)
                self.paths.append(dict(label=label,cls=type(mod).__name__,children=list(mod._modules),
                                  forward_names=list(code.co_names)if code else []))
    def track(self,i,name,value):
        a=value.index_select(0,self.one)
        b=value.index_select(0,self.two)
        r=(a.float()-b.float()).abs()
        self.path.append(((self.phase,self.step,i,name),r.flatten(1).amax(1)))

    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        y,w=super().__call__(mod,q,k,v,attention_mask,**kw)
        m=self.page.model;i=m.layers.get(id(mod))
        if i is None:return y,w
        owner=m.rule['owner'][i]
        if self.audit:
            for tag,x in [('q',q),('suffix_k',k),('suffix_v',v)]:self.track(i,tag,x)
        if owner not in self.gs:
            if self.audit:self.track(i,'attention',y)
            return y,w
        assert i in m.rule['full']and q.size(1)%k.size(1)==0
        assert not kw.get('dropout',0.) and not kw.get('softcap'),"unsupported native nonlinear score"
        scale=kw['scaling']
        if i not in self.info:
            self.info[i]=dict(owner=owner,scale=float(scale),softcap=kw.get('softcap'),
                H=q.size(1),kv_heads=k.size(1),dim=q.size(-1),sdpa_kwargs=list(kw),
                suffix_mask=str(getattr(attention_mask,'dtype',None)),gqa=[j*k.size(1)//q.size(1) for j in range(q.size(1))])
        s=self.page.s;e=self.page.start
        B,H,T,D=q.shape
        phase,step=self.phase,self.step
        valid=(torch.arange(T,device=q.device)[None]+self.history>=self.padding[:,None])
        if self.old:
            z,old,joint=ops.legacy(y,q,k,v,self.ls[owner],self.ip[owner],s,scale,self.padmask,i,self.gs,m.tag=='B')
            gap=torch.stack([(old[1]-y[1].float()).abs().amax(),(joint[2]-y[2].float()).abs().amax(),
                             (z[6]-y[6]).abs().amax().float()])
            self.compact.append(((phase,step,i),gap))
        else:
            pk,pv=self.tables[owner]
            assert self.bias[owner].size(1)==e
            kj=torch.cat((pk,k),2)
            ki=torch.cat((self.alt[owner],k),2)
            vals=torch.cat((pv,v),2)
            text=ops.combine_mask(B,T,k.size(2),self.padmask,q.device,q.dtype)
            mask=torch.nn.functional.pad(text,(e,0),value=0.)
            direct,split,shift,parts=ops.four(q,kj,ki,vals,mask,s,e,scale)
            d,u=_err(split,shift,valid)
            eq=(shift[:4]-direct[:4]).abs().amax()
            # Force readback of matching slots without borrowing any slot's output.
            z=torch.cat((y[:2],direct[2:4].transpose(1,2).to(y.dtype),
                         split[4:8].transpose(1,2).to(y.dtype),shift[8:].transpose(1,2).to(y.dtype)),0)
            nd=(direct.transpose(1,2)-y.float()).abs()
            nd.masked_fill_(~valid[:,:,None,None],0.)
            self.compact.append(((phase,step,i),torch.stack([d.amax(),u.amax(),eq,nd.amax()])))
            if step==0 and phase in ('first','fixed'):
                A,Bv,Tv,alpha=parts
                hd=[d,u,nd.amax((1,3)),alpha[:,:,-1],Bv[:,:,-1]-A[:,:,-1],Bv[:,:,-1]-Tv[:,:,-1]]
                if self.audit:
                    ref=ops.reference(q[:,:,-1:],kj,ki,vals,mask[:,:,-1:],s,e,scale)
                    hs=(split[:,:,-1:]-ref).abs().amax((2,3))
                    hz=(shift[:,:,-1:]-ref).abs().amax((2,3))
                    hd.extend([hs,hz])
                self.head.append(((phase,i),torch.stack(hd,-1).float()))
        if self.audit:self.track(i,'attention',z)
        return z,w

    def report(self,keep):
        assert set(self.info)=={i for i,x in enumerate(self.page.model.rule['owner'])if x in self.gs}
        def align(items):
            if not items:return []
            shape={tuple(v.shape)for _,v in items}
            assert len(shape)==1
            raw=torch.stack([v for _,v in items])
            assert torch.isfinite(raw).all().item()
            return list(zip([k for k,v in items],raw.tolist()))
        grouped=align(self.compact)
        vals=torch.tensor([z for k,z in grouped],dtype=torch.float64)
        desc=['old_native','joint_native','noop']if self.old else ['split_shift_max','tolerance_ratio','self_shift','native_direct']
        hi=vals.amax(0).tolist()
        worst=vals.argmax(0).tolist()
        traces=[(k,v)for k,v in self.path if (k[0],k[1])in keep]
        ok=hi[2]==0. and (self.old or hi[1]<=1.)
        return dict(reads=self.info,operators=self.paths,local_ok=ok,maxima=dict(zip(desc,hi)),
            worst_at={k:grouped[r][0]for k,r in zip(desc,worst)},
            p50_p95=torch.quantile(vals,torch.tensor([.5,.95],dtype=torch.float64),dim=0).tolist(),
            head_columns=['abs','ratio','native_direct','alpha_mass','lse_mass_minus_content','log_odds']+
                         (['fp64_split','fp64_shift']if self.audit else []),
            heads=align(self.head),layer_pairs=[[self.names[a],self.names[b]]for a,b in self.pairs],
            trace=align(traces),calls=len(grouped),events=grouped if self.audit else [])
    def cleanup(self):
        for h in self.handles:h.remove()
        self.handles.clear()


def _replay(p,packets):
    import low_archive
    return low_archive.replay(p.model,packets)


def _decode(ctrl,p,seqs,phase,generate):
    assert len(seqs)==len(ctrl.arms)
    ctrl.phase=phase;ctrl.step=0
    dev=p.full[0][0].device
    n=len(seqs);T=max(map(len,seqs))
    assert T+p.start+24<p.model.rule['window'] and min(map(len,seqs))>0
    ctrl.maxlen=T
    ctrl.padding=torch.tensor([T-len(x)for x in seqs],device=dev)
    ctrl.padmask=torch.zeros(n,T,dtype=p.full[0][0].dtype,device=dev)
    ctrl.padmask.masked_fill_(torch.arange(T,device=dev)[None]<ctrl.padding[:,None],-torch.inf)
    x=torch.tensor([[2]*(T-len(row))+list(row)for row in seqs],device=dev)
    ends=x.new_tensor(p.model.ends)
    done=torch.zeros(n,dtype=torch.bool,device=dev)
    steps=[];margins=[];comparisons=[]
    past=None;history=0
    for step in range(24 if generate else 1):
        ctrl.step=step
        z,past=ctrl.forward(x,past,history)
        z=z[:,0].float()
        if step==0:first=z.clone()
        history+=x.size(1)
        x=z.argmax(-1,keepdim=True)
        tops=z.topk(2,dim=-1).values
        margins.append(tops[:,0]-tops[:,1]);steps.append(x[:,0])
        if hasattr(ctrl,'pairs'):
            pick=z.index_select(0,ctrl.one)-z.index_select(0,ctrl.two)
            comparisons.append(pick.abs().amax(1))
        done|=(x==ends[None]).any(1)
        if not generate or bool(done.all()):break
    ids=torch.stack(steps,1).tolist();gaps=torch.stack(margins,1)
    assert torch.isfinite(gaps).all().item()
    diff=torch.stack(comparisons).tolist()if comparisons else []
    return dict(z=first,ids=ids,margins=gaps.tolist(),diff=diff,
                answers=[p.model.answer(v)for v in ids]if generate else None,
                hashes=[ident(v)for v in seqs],lengths=list(map(len,seqs)),width=T)


def _kl(teacher,z):
    a=teacher.double().log_softmax(-1)
    d=(a.exp()*(a-z.double().log_softmax(-1))).sum(-1)
    if not torch.isfinite(d).all().item():raise FloatingPointError('invalid divergence')
    return d.tolist()


def _teacher(p,first,fixed,n):
    ctrl=_replay(p,[(p.start,p.full)]*n)
    out=[]
    for seq,key in [(first,'first'),(fixed,'fixed')]:
        z=_decode(ctrl,p,[seq]*n,key,False)['z']
        assert torch.equal(z,z[:1].expand_as(z))
        out.append(z[0].clone())
    return out

def _valid_ids(raw,i,ends):
    ids=raw['ids'][i]
    return ids[:next((j+1 for j,v in enumerate(ids)if v in ends),len(ids))]


def _compare_runs(names,pairs,phases,p):
    out={};keep={(k,0)for k in phases}
    for turn,a in phases.items():
        rows={}
        for pair,(j,k) in enumerate(pairs):
            s,t=[_valid_ids(a,q,p.model.ends)for q in (j,k)]
            common=a['hashes'][j]==a['hashes'][k]
            pos=next((i for i,(u,v)in enumerate(zip(s,t))if u!=v),None)
            end=pos+1 if pos is not None else min(len(s),len(t))
            if pos is not None and common:keep.add((turn,pos))
            rec=dict(same_prompt=common,same_sequence=s==t,
                     first_diff=pos,first_logit_max=a['diff'][0][pair]if common else None,
                     common_max=max(row[pair]for row in a['diff'][:end])if common else None)
            if pos is not None:
                rec.update(ids=[s[pos],t[pos]],margins=[a['margins'][h][pos]for h in (j,k)])
            rows[names[j]+'__'+names[k]]=rec
        out[turn]=rows
    return out,keep


def _answers(p,names,phases,teacher):
    x,y=phases['first'],phases['fixed']
    kl1,kl2=(_kl(t,z['z'])for t,z in zip(teacher,(x,y)))
    ans={}
    for j,name in enumerate(names):
        z={}
        for turn,a in phases.items():
            ids=_valid_ids(a,j,p.model.ends)
            z[turn]=dict(ids=ids,margins=a['margins'][j][:len(ids)],length=a['lengths'][j],width=a['width'])
        u=phases.get('own')
        ans[name]=dict(first=x['answers'][j]if u else None,own=u['answers'][j]if u else None,
                       history=u['hashes'][j]if u else None,kl=[kl1[j],kl2[j]],sequence=z)
    return ans


def _run(p,ctrl,names,first,fixed,probe,teacher):
    n=len(names)
    try:
        phases={'first':_decode(ctrl,p,[first]*n,'first',not probe),
                'fixed':_decode(ctrl,p,[fixed]*n,'fixed',False)}
        if not probe:
            own=[p.seq(1,ans['text'])for ans in phases['first']['answers']]
            phases['own']=_decode(ctrl,p,own,'own',True)
        if teacher is None:teacher=[phases[k]['z'][0]for k in ('first','fixed')]
        ans=_answers(p,names,phases,teacher)
        out=dict(names=names,answers=ans)
        if isinstance(ctrl,Watch):
            compared,keep=_compare_runs(names,ctrl.pairs,phases,p)
            out.update(compare=compared,diagnostics=ctrl.report(keep))
            if ctrl.old:
                for phase in compared.values():
                    for label in ('old__no_op','old__old_copy','full__full_copy'):
                        r=phase[label]
                        assert r['same_prompt'] and r['same_sequence'] and r['first_logit_max']==0,(label,r)
        return out
    finally:
        if isinstance(ctrl,Watch):ctrl.cleanup()


def _watched(p,gs,ls,ip,first,fixed,probe,audit,teacher,old=False):
    if old:
        packets=[(p.start,p.full)if n in ('full','full_copy')else ip if n=='end'else ls for n in ops.OLD]
    else:
        packets=[ip if j else ls for j in ops.SHAPE]
    ctrl=_replay(p,packets)
    ctrl.__class__=type('A10Replay',(Watch,ctrl.__class__),{})
    ctrl.init_watch(p,gs,ls,ip,old,audit)
    return _run(p,ctrl,ctrl.names,first,fixed,probe,teacher)


def _audit_nohook(p,ls,ip,first,fixed,probe,teacher):
    # Same 12-slot shape, all reads unmodified. Only fixed common inputs are equivalent:
    # own histories can pad to a different width after the first answers diverge.
    ctrl=_replay(p,[ip if j else ls for j in ops.SHAPE])
    return _run(p,ctrl,ops.NAMES,first,fixed,probe,teacher)['answers']


@torch.inference_mode()
def run_page(p,packets,*,scope='all',probe=False,audit=False,legacy=False,native=None):
    """All arguments in memory. See aa10_interface.md. No archives or labels opened here."""
    assert scope in ('private','all') and len(packets)>0
    assert not legacy or (scope=='private'and 'J'in packets)
    if p.full[0][0].is_cuda:
        assert not torch.backends.cuda.matmul.allow_tf32
    first,fixed=p.histories()
    out=dict(version=1,scope=scope,probe=probe,audit=audit,common=[ident(first),ident(fixed)],layouts={})
    seen={}
    for label,row in packets.items():
        ls=row['ls'];gs,ip=_ok(p,ls,row['ip'],scope)
        seen[label]=(ls,ip,gs)
    if legacy:
        ls,ip,gs=seen['J']
        out['legacy']=_watched(p,gs,ls,ip,first,fixed,probe,audit,None,True)
    teacher12=_teacher(p,first,fixed,len(ops.NAMES))
    teacher1=None if native is not None else _teacher(p,first,fixed,1)
    for label,(ls,ip,gs)in seen.items():
        rec=_watched(p,gs,ls,ip,first,fixed,probe,audit,teacher12)
        rec['sources']=gs
        rec['readers']=[i for i,v in enumerate(p.model.rule['owner'])if v in gs]
        rec['changed']=[i for i in gs if not torch.equal(ls[1][i][0],ip[1][i][0])]
        if audit:
            shut=_audit_nohook(p,ls,ip,first,fixed,probe,teacher12)
            rec['nohook']={}
            for k in ['native0','native1']:
                a=rec['answers'][k];b=shut[k]
                check=dict(first=a['first']==b['first'],own=a['own']==b['own'],
                       first_ids=a['sequence']['first']['ids']==b['sequence']['first']['ids'],
                       own_same_width=probe or a['sequence']['own']['width']==b['sequence']['own']['width'],
                       kl_gap=max(abs(v-w)for v,w in zip(a['kl'],b['kl'])))
                rec['nohook'][k]=check
                assert check['first']and check['first_ids']and check['kl_gap']<1e-8
        for k,packet in enumerate((ls,ip)):
            name=f'solo{k}'
            if native is None:
                v=_run(p,_replay(p,[packet]),[name],first,fixed,probe,teacher1)['answers'][name]
            else:
                v=native[label][name]
                assert isinstance(v['sequence'],dict)and len(v['kl'])==2
            rec['answers'][name]=v
        out['layouts'][label]=rec
    return out

