"""A0-A3 and path controls. Diagnostic donors are isolated runs, not file layouts."""
from pathlib import Path
import os,sys,time,json,hashlib,argparse,math
import torch
import a9math as am


class Spec:
    def __init__(self,name,base,*,follow=None,swap=None,monly=None,query=None,content=None,
                 alpha=None,wrong=False,raw=False):
        self.name=name
        self.base=base
        self.follow=follow
        self.swap=swap or {}       # reader -> physical source version, entire suffix
        self.monly=monly or {}     # reader -> version used only for conditional m
        self.query=query           # another arm's target query
        self.content=content       # alternative visual contents at the single target
        self.alpha=alpha
        self.wrong=wrong
        self.raw=raw


class Plan:
    def __init__(self,page,base="qu33"):
        self.p=page
        self.model=page.model
        self.rule=page.model.rule
        self.owner=self.rule["owner"]
        self.S=self.rule["sources"]["global"][-1]
        self.readers=[j for j,k in enumerate(self.owner) if k==self.S]
        self.target={"B":24,"N":24,"E":29,"M":29}[self.rule["tag"]]
        assert self.readers[0]==self.S and self.target in self.readers[1:]
        if self.rule["tag"]=="B":
            assert self.readers==[14,19,24,29,34]
        self.early=[i for i in self.readers if i<self.target]
        self.other=[i for i in range(self.target) if i not in self.early]
        self.future=[i for i in self.readers if i>self.target]
        self.base=base
        self.rows=[]
        self.banks={"full":page.full}
        self.notes={}
        self.equal=[]
        self.query_equal=[]
        self.capture_layers={self.S,self.target}
        self.s=page.s
        self.end=page.start
        assert self.end==self.s+page.N
        self.device=page.full[0][0].device
        self.dtype=page.full[0][0].dtype
        self.add("full","full")

    def add(self,name,base=None,**kwargs):
        assert name not in [x.name for x in self.rows]
        self.rows.append(Spec(name,base or self.base,**kwargs))
        return name

    def guide(self,name,layers,version="full",monly=False):
        replace={i:version for i in layers}
        return self.add("d_"+name,follow=name,**({"monly":replace} if monly else {"swap":replace}))

    def donor(self,name,layers,version="full",monly=False,**kwargs):
        dn=self.guide(name,layers,version,monly)
        self.add(name,query=dn,**kwargs)
        return dn

    def bank(self,name):
        if name not in self.banks:
            self.banks[name]=self.p.bank(name)
        return self.banks[name]

    def table(self,name,layout):
        if name not in self.banks:
            self.banks[name]=[self.p.kv(i,tuple(u)) for i,u in enumerate(layout)]
        return name

    def same_source(self,i):
        return self.owner[i]==self.S

    def finish(self):
        self.names=[r.name for r in self.rows]
        self.ix={n:i for i,n in enumerate(self.names)}
        self.real=[r.name for r in self.rows if not r.follow]
        self.parents=[self.ix[r.follow or r.name]for r in self.rows]
        self.qids=[self.ix[r.query or r.name]for r in self.rows]
        self.aids=[self.ix[r.alpha or r.name]for r in self.rows]
        for r in self.rows:
            if r.follow:
                assert self.rows[self.ix[r.follow]].follow is None
            if r.query:
                assert self.rows[self.ix[r.query]].follow in (None,r.name)
        return self

    def describe(self):
        return dict(source=self.S,target=self.target,readers=self.readers,base=self.base,notes=self.notes,
                    arms=[vars(r)for r in self.rows],equal=self.equal,query_equal=self.query_equal)

    def diagnostics(self,runner,q,alpha,t,m,update,target_k,target_v,target_mask,scale):
        return update

    def at_target(self,runner,q,alpha,t,m,new,ks,vs,vm,scale):
        if runner.measure:
            self.measure_target(runner,q,alpha,m,new,ks,vs,vm,scale)
        return self.diagnostics(runner,q,alpha,t,m,new,ks,vs,vm,scale)

    def measure_target(self,runner,q,alpha,m,new,ks,vs,vm,scale):
        z=self.ix
        v=torch.stack([am.norm2(q[i]-q[0]) for i in range(len(self.rows))])
        mu=(m-m[:1]).square().sum(-1).mean((1,2))
        a=alpha.flatten(1).mean(1)
        runner.trace["reader"]=am.finite_array(torch.stack([v,mu,a],1))
        runner.trace["query_checks"]={}
        for left,right in self.query_equal:
            gap=(q[z[left]]-q[z[right]]).abs().max()
            runner.trace["query_checks"][left+"="+right]=float(gap)
            if not torch.equal(q[z[left]],q[z[right]]):
                raise AssertionError(("target query mismatch",left,right,float(gap)))
        for name in self.real:
            d=self.rows[z[name]]
            if d.query:
                err=q[z[d.query]]-q[z[name]]
                wrong=am.wrong_query(q[z[name]],q[z[d.query]])-q[z[name]]
                runner.trace.setdefault("dq",{})[name]=float(am.norm2(err))
                if d.wrong:
                    gap=(err.norm(dim=-1)-wrong.norm(dim=-1)).abs().max()
                    runner.trace.setdefault("wrong_norm",{})[name]=float(gap)
                    assert float(gap)<.0002


class Paths(Plan):
    def __init__(self,p,base):
        super().__init__(p,base)
        all_before=list(range(self.target))
        self.add("raw",raw=True)
        self.add("C")
        self.add("self",query="C")
        self.add("sham",raw=True)
        self.donor("fixQ",all_before)
        self.add("fixKV",content="full")
        self.donor("both",all_before,content="full")
        self.add("alpha",alpha=self.guide("alpha",all_before))
        self.donor("same",self.early)
        self.donor("other",self.other)
        self.donor("none",[])
        for layer in self.early:
            self.donor("same"+str(layer),[layer])
        self.donor("depth",[i-1 for i in self.early])
        self.donor("late",self.future)
        self.add("post",swap={i:"full" for i in self.future})
        self.donor("m_same",self.early,monly=True)
        self.donor("m_other",self.other,monly=True)
        self.donor("m_both",all_before,monly=True)
        self.donor("wrong",self.early,wrong=True)
        self.add("duplicate")
        self.equal=[("raw","sham"),("C","self"),("C","none"),("C","late"),("C","duplicate")]
        self.query_equal=[("full","d_fixQ"),("full","d_both"),("C","self"),("C","d_none"),
                          ("C","d_late"),("C","post"),("C","fixKV"),("C","fixQ")]
        self.finish()

    def measure_target(self,runner,q,alpha,m,new,ks,vs,vm,scale):
        super().measure_target(runner,q,alpha,m,new,ks,vs,vm,scale)
        cc,fc,cf,ff=[new[self.ix[x]]for x in ("C","fixQ","fixKV","both")]
        runner.trace["identity"]=am.decompose(cc,fc,cf,ff)
        for name in ("self","none","late","duplicate"):
            assert torch.equal(cc,new[self.ix[name]]),name
        assert torch.equal(ff,new[0])
        # The direct concatenated matmul can have a different FP32 reduction shape.
        closure=float((ff-m[0]).abs().max())
        assert closure<.002,closure
        runner.trace["conditional_max"]=closure
        runner.trace["q_restore_difference"]=float(am.norm2(fc-cc))
        runner.trace["kv_restore_difference"]=float(am.norm2(cf-cc))

class Cross(Plan):
    def __init__(self,p,weights):
        super().__init__(p,"cal")
        import tight_plan as solve
        names=["cal","qu33","qcredit"]
        versions={"f":"full","six":"qcredit","three":"qu33"}
        owner=self.S
        v=self.rule
        prices=v["price"]
        configs=p.meta["config"]
        assert configs["qu33"][owner]==[p.N,3,3] and configs["qcredit"][owner]==[p.N,6,6]
        assert configs["cal"][owner]==[p.N,16,16]
        H=v["heads"]
        fees={}
        for a in names:
            z=0
            for i,(n,kb,vb)in enumerate(configs[a]):
                if i==owner:
                    continue
                d=prices[i]//(4*H)
                z+=n*prices[i] if kb==vb==16 else H*(4*d+4*n+n*d*(kb+vb)//8)
            fees[a]=z
        for a in ("qu33","qcredit"):
            ids=[i for i in range(len(prices))if i!=owner]
            cost=min(prices[i]for i in ids)
            for direction in ("lo","hi"):
                budget=(fees[a]+(cost-1 if direction=="hi" else 0))//cost
                rows=solve.solve([weights[i]for i in ids],[prices[i]//cost for i in ids],
                                 (p.N+15)//16,p.N,budget)
                bank=list(p.full)
                for i,n in zip(ids,rows):
                    ix=list(range(p.s))+[p.s+j for j in sorted(p.div[:n])]
                    take=torch.tensor(ix,dtype=torch.long,device=self.device)
                    bank[i]=tuple(z.index_select(2,take)for z in bank[i])
                label=a+"_"+direction
                self.banks[label]=bank
                fees[label]=sum(prices[i]*n for i,n in zip(ids,rows))
                assert abs(fees[label]-fees[a])<cost
                assert (fees[label]<=fees[a] if direction=="lo" else fees[label]>=fees[a])
                names.append(label)
        d=prices[owner]//(4*H)
        fees_s={"f":p.N*prices[owner],"six":H*(4*d+4*p.N+p.N*d*12//8),
                "three":H*(4*d+4*p.N+p.N*d*6//8)}
        self.notes=dict(non_S_bytes=fees,S_bytes=fees_s,common=4*(8+v["n"]+5*len(prices))+p.s*sum(prices))
        for a in names:
            for tag,version in versions.items():
                self.add(a+"_"+tag,a,swap={i:version for i in self.readers})
                if a in ("cal","qu33","qcredit"):
                    self.add("lock_"+a+"_"+tag,a,swap={i:version for i in self.readers},query="full")
        self.add("dup","qu33")
        self.equal=[("dup","qu33_three")]
        self.finish()


class Synthetic(Plan):
    """A3. Fixed compressed recipient. Vary only early S access in a guide and current S in m."""
    def __init__(self,p,table):
        super().__init__(p,"A")
        assert self.S==14
        self.table("A",table[0])
        self.table("V",table[2])
        self.table("U",table[1])
        assert [tuple(t[14])for t in table]==[(4,4),(4,4),(5,5),(5,5)]
        for i in range(15):
            if i!=14:
                assert table[0][i]==table[2][i]
        self.add("cc")
        self.donor("early",self.early,"V")
        self.add("current",content="V")
        self.donor("both",self.early,"V",content="V")
        self.donor("wrong",self.early,"V",wrong=True)
        self.donor("other",[i for i in range(self.target)if self.owner[i]in (12,13)],"U")
        self.donor("future",self.future,"V")
        self.add("post",swap={i:"V"for i in self.future})
        self.add("noop")
        self.add("raw",raw=True)
        self.query_equal=[("cc","current"),("cc","early"),("cc","both"),("cc","post"),("cc","d_future")]
        self.equal=[("cc","noop"),("cc","future")]
        self.finish()

    def measure_target(self,r,q,alpha,m,new,ks,vs,vm,scale):
        super().measure_target(r,q,alpha,m,new,ks,vs,vm,scale)
        a,b,c,d=[new[self.ix[label]]for label in ("cc","early","current","both")]
        r.trace["same_source_H2"]=float(am.norm2(d-b-c+a))
        r.trace["early_D2"]=float(am.norm2(b-a))
        r.trace["current_D2"]=float(am.norm2(c-a))


def expand_bank(plan,name,owner):
    """Keep post-RoPE positions exactly as stored. Undo compact packing by a masked scatter."""
    p=plan.p
    K,V=plan.bank(name)[owner]
    n=K.size(2)-p.s
    assert K.shape==V.shape and K.size(0)==1 and 0<n<=p.N
    assert 4*K.size(1)*K.size(-1)==plan.rule["price"][owner]
    for x,r in zip((K,V),p.full[owner]):
        assert x.dtype==plan.dtype and torch.equal(x[:,:,:p.s],r[:,:,:p.s])
    mask=K.new_zeros(p.start)
    if n==p.N:
        return K[0],V[0],mask
    index=torch.tensor(list(range(p.s))+[j+p.s for j in sorted(p.div[:n])],device=K.device)
    mask.fill_(-torch.inf)
    mask[index]=0
    out=[]
    for x,r in zip((K,V),p.full[owner]):
        assert torch.equal(x,r.index_select(2,index)),("ranked rows disagree",name,owner,n)
        out.append(torch.zeros_like(r[0]).index_copy_(1,index,x[0]))
    return out[0],out[1],mask


class Runner:
    def __init__(self,plan,engine,rolling=False):
        self.plan=plan
        self.e=engine
        self.m=plan.model
        self.rolling=rolling
        self.size=len(plan.rows)
        self.dev=plan.device
        self.kv={}
        self.rows={}
        self.early={}
        p=plan.p
        def table(name,o):
            if (name,o) not in self.kv:
                self.kv[name,o]=expand_bank(plan,name,o)
            return self.kv[name,o]
        packs={}
        for i,owner in enumerate(plan.owner):
            key=(owner,tuple(t.swap.get(i,t.base)for t in plan.rows))
            if key not in packs:
                raw=[table(label,owner)for label in key[1]]
                packs[key]=tuple(torch.stack(q)for q in zip(*raw))
            self.rows[i]=packs[key]
            selected=[(j,t.monly[i])for j,t in enumerate(plan.rows)if i in t.monly]
            if selected:
                assert i<plan.target
                h=[table(name,owner)for _,name in selected]
                self.early[i]=([j for j,_ in selected],*(torch.stack(t)for t in zip(*h)))
        c=plan.target
        q=[table(t.content or t.swap.get(c,t.base),plan.S)for t in plan.rows]
        self.contents=tuple(torch.stack(t)for t in zip(*q))
        self.targets=[j for j,t in enumerate(plan.rows)if not t.raw]
        self.guide_ids=torch.tensor(plan.parents,device=self.dev)
        self.query_ids=torch.tensor(plan.qids,device=self.dev)
        self.alpha_ids=torch.tensor(plan.aids,device=self.dev)
        self.wrong=[j for j,t in enumerate(plan.rows)if t.wrong]
        self.trace={}
        self.measure=False
        self.collect_queries={}

    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.m.layers.get(id(mod))
        if i is None:
            return self.e.ORIG(mod,q,k,v,attention_mask,**kw)
        assert i==len(self.seen) and self.history+q.size(2)==k.size(2)
        self.seen.append(i)
        plan=self.plan
        s,e=plan.s,plan.end
        scale=kw["scaling"]
        a,b,pm=self.rows[i]
        K=torch.cat((a,k),2)
        V=torch.cat((b,v),2)
        n=q.size(2)
        M=q.new_zeros(self.size,1,n,K.size(2))
        M[:,:,:,:e]=pm[:,None,None,:]
        M[:,:,:,e:e+self.width]=self.padmask[:,None,None,:]
        if n>1:
            M[:,:,:,-n:]+=q.new_full((n,n),-torch.inf).triu_(1)
        kw.pop("is_causal",None)
        z,w=self.e.ORIG(mod,q,K,V,M,is_causal=False,**kw)
        if self.history and not self.rolling:
            return z,w
        if self.measure and i in plan.capture_layers:
            self.collect_queries[i]=q[:,:,-1:].float().clone()
        if i in self.early:
            ids,newk,newv,newmask=self.early[i]
            qa=q[ids]
            al,txt,_=am.partition(qa,K[ids],V[ids],M[ids],s,e,scale)
            ma=am.visual(qa,newk[:,:,s:e],newv[:,:,s:e],newmask[:,None,None,s:e],scale)
            z=z.clone()
            z[ids]=am.combine(al,txt,ma).transpose(1,2).to(z.dtype)
        if i==plan.target or i in getattr(plan,"extra_targets",()):
            # Exactly one logical position: the last real input token, never left padding.
            q0=q[:,:,-1:,:].float()
            al,txt,mu=am.partition(q0,K,V,M[:,:,-1:,:],s,e,scale)
            act=am.combine(al,txt,mu)
            if i==plan.target:
                ck,cv,cm=self.contents
                kk,vv,mm=ck[:,:,s:e],cv[:,:,s:e],cm[:,None,None,s:e]
                chosen=q0.index_select(0,self.query_ids)
                if self.wrong:
                    chosen[self.wrong]=am.wrong_query(q0[self.wrong],chosen[self.wrong])
                dest=am.visual(chosen,kk,vv,mm,scale)
                changed=plan.at_target(self,q0,al,txt,mu,dest,kk,vv,mm,scale)
                # Custom interventions may update m; normal rows keep their own alpha and text.
                changed=am.combine(al.index_select(0,self.alpha_ids),txt,changed)
                selected=self.targets
                if self.measure:
                    gap=(act.transpose(1,2)-z[:,-1:].float()).abs()
                    self.trace["direct_max"]=float(gap.max())
                    self.trace["direct_rms"]=float(gap.square().mean().sqrt())
                    self.trace["direct_bf16_max"]=float((act.transpose(1,2).to(z.dtype)-z[:,-1:]).abs().max())
                    assert torch.isfinite(changed).all()
            else:
                selected,changed=plan.extra(self,i,q0,al,txt,mu,K[:,:,s:e],V[:,:,s:e],M[:,:,-1:,s:e],scale)
            z=z.clone()
            z[selected,-1:]=changed[selected].transpose(1,2).to(z.dtype)
            if i==plan.target and "sham" in plan.ix:
                slot=plan.ix["sham"]
                z[slot,-1:]=z[slot,-1:].float().clone().to(z.dtype)
        return z,w

    def forward(self,x,cache,history):
        self.history=history
        self.seen=[]
        pos=am.masked_positions(self.plan.end,self.padding,history,x.size(1))
        if cache is None:
            cache=self.e.tr.DynamicCache(config=self.m.net.config.text_config)
        self.e.functions["sdpa"]=self
        try:
            out=self.m.net(input_ids=x,position_ids=pos,past_key_values=cache,use_cache=True,
                           return_dict=True,logits_to_keep=1)
        finally:
            self.e.functions["sdpa"]=self.e.SDPA
        assert len(self.seen)==self.m.L
        return out.logits[:,-1].float(),out.past_key_values

    def phase(self,seqs,width,generate,*,same_history,measure=True):
        pl=self.plan
        assert len(seqs)==self.size and all(v==seqs[p]for v,p in zip(seqs,pl.parents))
        assert all(0<len(seq)<=width for seq in seqs) and pl.end+width+24<pl.rule['window']
        if same_history:
            assert all(v==seqs[0]for v in seqs)
        self.width=width
        self.padding=torch.tensor([width-len(v) for v in seqs],device=self.dev)
        self.padmask=torch.zeros((self.size,width),dtype=pl.dtype,device=self.dev)
        self.padmask.masked_fill_(torch.arange(width,device=self.dev)[None]<self.padding[:,None],-torch.inf)
        x=torch.tensor([[2]*(width-len(v))+v for v in seqs],device=self.dev,dtype=torch.long)
        self.trace={}
        self.collect_queries={}
        cache=None
        history=0
        finished=torch.zeros(self.size,dtype=torch.bool,device=self.dev)
        stop=x.new_tensor(self.m.ends)
        outputs=[]
        active=[pl.ix[v] for v in pl.real]
        for j in range(24 if generate else 1):
            self.measure=measure and same_history and j==0
            z,cache=self.forward(x,cache,history)
            if not j:
                first=z.clone()
                assert torch.isfinite(first).all()
                for a,b in pl.equal:
                    ia,ib=pl.ix[a],pl.ix[b]
                    assert seqs[ia]==seqs[ib] and torch.equal(first[ia],first[ib]),(a,b,"first")
            history+=x.size(1)
            token=z.argmax(-1).index_select(0,self.guide_ids)
            outputs.append(token)
            finished|=(token[:,None]==stop[None,:]).any(1)
            if not generate or bool(finished[active].all()):
                break
            x=token[:,None]
        ids=torch.stack(outputs,1).tolist()
        assert all(v==ids[p]for v,p in zip(ids,pl.parents))
        for a,b in pl.equal:
            assert ids[pl.ix[a]]==ids[pl.ix[b]],(a,b,"greedy")
        ans={key:self.m.answer(ids[pl.ix[key]])for key in pl.real} if generate else {}
        # Full-vocabulary KL is valid only under a common prompt, never between own histories.
        kl=am.finite_array(am.kl(first[0],first)) if same_history else []
        rec=dict(width=width,steps=len(ids[0]),generated=generate,common=same_history,
                 input_hash=[am.signature(v)for v in seqs],lengths=list(map(len,seqs)),
                 tops=first.argmax(-1).tolist(),kl=kl,answers=ans,trace=self.trace,
                 fed_hash=[am.signature(seq+v[:-1])for seq,v in zip(seqs,ids)],donor_check=True)
        if same_history and hasattr(pl,"four_groups"):
            rec["tables"]={key:am.four(first[0],first[ix])for key,ix in pl.four_groups.items()}
        return first,rec


def evaluate(plan,engine,free,rolling,repeat):
    runner=Runner(plan,engine,rolling)
    page=plan.p
    first,fixed=page.histories()
    def step(inputs,width,generate,common):
        z,rec=runner.phase(inputs,width,generate,same_history=common)
        if repeat:
            zz,again=runner.phase(inputs,width,generate,same_history=common,measure=False)
            assert torch.equal(z,zz)and rec["answers"]==again["answers"]
            rec["repeat"]=True
        else:
            rec["repeat"]=False
        return rec
    one=step([first]*runner.size,len(first),free,True)
    own=None
    if free:
        own=[page.seq(1,one["answers"][plan.names[parent]]["text"])for parent in plan.parents]
    width=max(128,len(fixed),max(map(len,own))if own else 0)
    two=step([fixed]*runner.size,width,free,True)
    auto=step(own,width,True,False)if free else None
    if free:
        for i,k in enumerate(plan.names):
            if k in plan.real and own[i]==fixed:
                assert two["answers"][k]==auto["answers"][k],(k,"identical input drift")
    return dict(design=plan.describe(),first=one,fixed=two,own=auto)


def make_plan(part,p,version,core,weights):
    if part=="A0":
        return Cross(p,weights)
    if part=="A1":
        return Paths(p,version)
    if part=="A3":
        return Synthetic(p,core.TABLES["N"])
    if part=="A2low":
        table=core.TABLES["N"]
        label="low"+str(version)
        # One natural corner as recipient. Every low-rate prefix is constructed before reading questions.
        p._memo[label]=p.layout(table[int(version)])
        return Paths(p,label)
    import a9locks
    return a9locks.Lock(p,core.TABLES[part],version)


def variants(args):
    if args.part=="A1":
        return args.bases.split(",")
    if args.part=="A2low":
        return list(args.corners)
    if args.part in ("A0","A3"):
        return [args.part]
    return ["remove" if args.remove else "free" if args.free else "lock"]


@torch.inference_mode()
def run(args):
    import core9 as core
    import engine4 as e
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    assert args.tag=="B" or args.part in ("A1","A0")
    assert not args.every or args.free and args.part in ("A1","A2low","A3")
    assert not args.remove or args.part in ("N","X","W") and not args.free
    assert not args.free or args.part not in ("A0",)
    assert all(k in ("qu33","qcredit","cal","qjoint_rate") for k in args.bases.split(","))
    assert set(args.corners)<=set("0123")
    dest=Path(args.job)
    assert not dest.exists()
    m=e.Model(args.tag)
    dest.mkdir(exist_ok=False)
    source=Path("../R6")/("Price"+("Fix" if args.tag=="B"else "")+args.tag)/"env.json"
    ref=core.read(source)
    assert ref["prior"]==m.rule
    groups=variants(args)
    env=core.stamp(m,__file__)
    env.update(math=core.digest(am.__file__),origin=core.digest(source),part=args.part,split_name=args.split,
               variants=groups,autonomous=args.free,every_step=args.every,removal=args.remove,
               uuid=str(torch.cuda.get_device_properties(0).uuid),input_order=core.SPLIT[args.split],
               torch_tf32=torch.backends.cuda.matmul.allow_tf32,dialog=core.digest(Path(e.__file__).parent/'dialog_io.py'))
    if args.part in ("N","X","W"):
        import a9locks
        env["locks"]=core.digest(a9locks.__file__)
    core.write(dest/"env.json",env)
    start=core.cuda()
    for j,p in enumerate(core.pages(m,args.split)):
        torch.cuda.reset_peak_memory_stats()
        item=dict(index=p.idx,src=p.src,qids=[x["id"] for x in p.qs],N=p.N,s=p.s,start=p.start,
                  teacher=am.signature(p.teacher()),fixed_histories=[am.signature(seq)for seq in p.histories()],
                  codebook=am.signature(p.meta["config"]),prefix_sha={k:x["sha"] for k,x in p.meta["storage"].items()},
                  results={})
        for version in groups:
            t0=core.cuda()
            plan=make_plan(args.part,p,version,core,ref["policy"]["measures"]["joint"])
            val=evaluate(plan,e,args.free,args.every,j==0)
            val["seconds"]=core.cuda()-t0
            val["peak"]=int(torch.cuda.max_memory_allocated())
            item["results"][version]=val
            print(j,p.idx,version,len(plan.rows),round(val["seconds"],3),val["peak"]//2**20,flush=True)
            del plan
        core.write(dest/f"i{j:04d}.json",item)
    assert j+1==len(core.SPLIT[args.split])
    print("completed",j+1,round(core.cuda()-start,3),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    opt=argparse.ArgumentParser()
    opt.add_argument("job")
    opt.add_argument("tag",choices=["B","N","M","E"])
    opt.add_argument("part",choices=["A0","A1","A2low","A3","N","X","W"])
    opt.add_argument("--split",choices=["smoke","dev"],default="smoke")
    opt.add_argument("--free",action="store_true")
    opt.add_argument("--every",action="store_true")
    opt.add_argument("--remove",action="store_true")
    opt.add_argument("--bases",default="qu33,qcredit")
    opt.add_argument("--corners",default="0")
    run(opt.parse_args())
