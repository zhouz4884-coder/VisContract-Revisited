"""Fixed-prompt N / X / W interventions. Four corners ordered 00,10,01,11.
H operations here are for exactly matched histories only. Never combine different own prompts.
"""
from __future__ import annotations
import hashlib
import math
import torch
import a9path as path
import a9math as am

CORNERS=("00","10","01","11")


def delta(x):
    return x[3]-x[2]-x[1]+x[0]


def residual_stats(M,H,rhs):
    D=delta(M)
    gap=D-H
    nd,nh,ng=[x.float().norm()for x in (D,H,gap)]
    inner=(D.float()*H.float()).sum()
    projection=inner/(nh.square().clamp_min(1.e-30))
    orth=(D-projection*H).norm()
    identity=float((gap-rhs).abs().max())
    assert identity<.002 and torch.isfinite(orth)
    return dict(difference=float(nd),H=float(nh),gap=float(ng),cosine=float(inner/(nd*nh).clamp_min(1.e-30)),
                projection=float(projection),orthogonal=float(orth),identity_error=identity,
                head_delta=D.norm(dim=-1).flatten().tolist(),head_H=H.norm(dim=-1).flatten().tolist(),
                head_gap=gap.norm(dim=-1).flatten().tolist())


def condition(query,ks,vs,mask,scale,idx):
    # H uses only left-column entry queries and actual right-column 01 K,V, never 11.
    right=[idx[2],idx[2]]
    return am.visual(query[idx[:2]],ks[right],vs[right],mask[right],scale)


def wrong_directions(H,seed):
    gen=torch.Generator(device="cpu")
    gen.manual_seed(seed)
    noise=torch.randn(H.shape,dtype=torch.float32,generator=gen).to(H.device)
    perm=torch.randperm(H.size(-1),generator=gen).to(H.device)
    return dict(random=am.norm_match(noise,H),shuffle=H.index_select(-1,perm))


class Lock(path.Plan):
    def __init__(self,p,table,mode):
        super().__init__(p)
        assert self.S==14 and self.target==24
        assert mode in ("lock","free","remove")
        assert len(table)==4
        for i in range(len(table[0])):
            if i!=self.S:
                assert table[0][i]==table[2][i] and table[1][i]==table[3][i]
        assert table[0][14]==table[1][14] and table[2][14]==table[3][14]
        self.mode=mode
        self.versions=[self.table("cell"+key,a)for key,a in zip(CORNERS,table)]
        self.changed=[i for i,(a,b)in enumerate(zip(table[0],table[1]))if a!=b]
        self.notes=dict(corners=CORNERS,config=table,changed=self.changed,
                        costs=[sum((u//min(self.rule['price']))*sum(z)for u,z in zip(self.rule['price'],a))
                               for a in table],mode=mode)
        assert self.notes['costs'][0]==self.notes['costs'][1] and self.notes['costs'][2]==self.notes['costs'][3]
        self.labels={}
        self.group("raw",raw=True)
        self.group("natural")
        self.group("early",layers=self.early)
        self.group("lockQ",query=0)
        self.group("alpha",alpha=0)
        self.group("wrong",query=0,wrong=True)
        self.group("post",layers=self.future)
        if mode=="lock":
            self.group("early14",layers=[14])
            self.group("early19",layers=[19])
            self.group("rowQ",query="row")
            self.group("other",layers=[i for i in range(self.target)if self.owner[i]in self.changed])
            self.group("lateQ",query=0)
        if mode=="remove":
            for arm in ("zero","remove","half","reverse","random","shuffle","alpha_norm"):
                self.group(arm)
        # Avoid a short final GEMM tile in comparisons of bitwise duplicate rows.
        while (len(self.rows)+1)%8:
            self.add("pad"+str(len(self.rows)),self.versions[0],follow="natural_00")
        self.add("duplicate",self.versions[0])
        self.equal=[("duplicate","natural_00"),("early_00","natural_00"),("early_10","natural_10"),
                    ("lockQ_00","natural_00"),("alpha_00","natural_00"),("wrong_00","natural_00")]
        self.query_equal=[("early_00","early_01"),("early_10","early_11")]
        for c in CORNERS:
            self.query_equal.extend((("natural_"+c,"post_"+c),("natural_"+c,"lockQ_"+c)))
            if mode=="remove":
                self.equal.append(("zero_"+c,"natural_"+c))
        if mode=="lock":
            self.query_equal.extend([("other_00","other_10"),("other_01","other_11")])
        self.finish()
        self.four_groups={name:[self.ix[x]for x in names]for name,names in self.labels.items()}
        self.extra_targets=[i for i in self.readers[1:]if i!=self.target] if mode=="lock" else []
        self.capture_layers={self.S,self.target}
        self.rngseed=int(hashlib.sha256(("a9/H/v1/"+p.src).encode()).hexdigest()[:15],16)

    def group(self,name,*,layers=(),query=None,alpha=None,wrong=False,raw=False):
        names=[]
        for i,c in enumerate(CORNERS):
            label=name+"_"+c
            def guide(choice):
                if choice is None:
                    return None
                anchor=i%2 if choice=="row" else choice
                if self.mode!="free":
                    return "natural_"+CORNERS[anchor]
                return self.add("d_"+label,self.versions[anchor],follow=label)
            q=guide(query)
            a=guide(alpha)
            # All S before r are read from column 0. Other-source locks use row 0, same column.
            selected=(i//2)*2 if name=="other" else (i%2)
            replace={j:self.versions[selected] for j in layers}
            self.add(label,self.versions[i],query=q,alpha=a,wrong=wrong,raw=raw,swap=replace)
            names.append(label)
        self.labels[name]=names

    def describe(self):
        return dict(**super().describe(),groups=self.four_groups)

    def extra(self,runner,i,q,alpha,t,m,k,v,mask,scale):
        # Every later S query is replaced on the prediction position only. 14 itself stays native.
        ids=self.four_groups["lateQ"]
        j=self.ix["natural_00"]
        result=am.combine(alpha,t,m)
        out=am.visual(q[j:j+1].expand(4,-1,-1,-1),k[ids],v[ids],mask[ids],scale)
        result[ids]=am.combine(alpha[ids],t[ids],out)
        return ids,result

    def at_target(self,runner,q,alpha,t,m,new,ks,vs,vm,scale):
        if not runner.measure:
            # Repeats of the fixed H study also need the removal itself, not the diagnostics.
            if self.mode=="remove":
                return self.remove(runner,q,alpha,t,new,ks,vs,vm,scale,False)
            return new
        self.measure_target(runner,q,alpha,m,new,ks,vs,vm,scale)
        # Verify first reads: S cannot change its own incoming Q. Changing future readers cannot either.
        first=runner.collect_queries[self.S]
        controls={}
        for group in self.four_groups:
            if group=="other":
                continue
            idx=self.four_groups[group]
            for a,b in ((0,2),(1,3)):
                assert torch.equal(first[idx[a]],first[idx[b]]),(group,"first S changed with column")
        for group in ("natural","early"):
            idx=self.four_groups[group]
            cross=condition(q,ks,vs,vm,scale,idx)
            M=new[idx]
            H=(cross[1]-cross[0])-(M[1]-M[0])
            rhs=(M[3]-M[2])-(cross[1]-cross[0])
            controls[group]=residual_stats(M,H,rhs)
            controls[group]["arrival_00_01"]=float((q[idx[0]]-q[idx[2]]).norm())
            controls[group]["arrival_10_11"]=float((q[idx[1]]-q[idx[3]]).norm())
            if group=="early":
                assert float(rhs.abs().max())<.002,controls[group]
        runner.trace["local"]=controls
        if self.mode=="remove":
            return self.remove(runner,q,alpha,t,new,ks,vs,vm,scale,True)
        return new

    def remove(self,runner,q,alpha,t,new,ks,vs,vm,scale,measure):
        index=self.four_groups
        base=index["natural"]
        M=new[base]
        cross=condition(q,ks,vs,vm,scale,base)
        H=(cross[1]-cross[0])-(M[1]-M[0])
        sign=H.new_tensor([1.,-1.,-1.,1.])[:,None,None,None]
        al=alpha[base]
        normals={"zero":H*0,"remove":H,"half":.5*H,"reverse":-H,
                 **wrong_directions(H,self.rngseed)}
        ans=new.clone()
        records={}
        for group,direction in normals.items():
            ids=index[group]
            step=-sign*direction[None]/4.
            ans[ids]=new[ids]+step
            if measure:
                assert torch.equal(q[ids],q[base]) and torch.equal(alpha[ids],al)
                assert torch.equal(new[ids],M) and torch.equal(t[ids],t[base])
                after=ans[ids]
                d=after-M
                row_err=max((d[0]+d[2]).abs().max(),(d[1]+d[3]).abs().max())
                col_err=max((d[0]+d[1]).abs().max(),(d[2]+d[3]).abs().max())
                local_err=(delta(after)-delta(M)+direction).abs().max()
                assert max(row_err,col_err,local_err)<.002
                # Outside a per-coordinate source envelope is sufficient, not necessary, for OOD.
                V=vs[ids].float().repeat_interleave(q.size(1)//vs.size(1),1)
                outside=(after<V.amin(2,keepdim=True)-1.e-5)|(after>V.amax(2,keepdim=True)+1.e-5)
                norm=(al*d).norm(dim=-1)
                mix1=am.combine(al,t[base],after).to(runner.plan.dtype).float()
                mix0=am.combine(al,t[base],M).to(runner.plan.dtype).float()
                records[group]=dict(row=float(row_err),column=float(col_err),identity=float(local_err),
                    outside_fraction=float(outside.float().mean()),outside_heads=int(outside.any(-1).sum()),
                    injected_norm=norm.flatten().tolist(),after_cast_norm=(mix1-mix0).norm(dim=-1).flatten().tolist())
        # Alpha-only direction, per-head output norm matched where feasible, with [0,1] clipping.
        ids=index["alpha_norm"]
        size=al*H.norm(dim=-1,keepdim=True)[None]/4
        axis=(M-t[base]).norm(dim=-1,keepdim=True)
        amp=size/axis.clamp_min(1.e-24)
        prefer=al-sign*amp
        alternate=al+sign*amp
        feasible=(prefer>=0)&(prefer<=1)
        uncapped=torch.where(feasible,prefer,alternate)
        upper=uncapped.clamp(0.,1.)
        if measure:
            assert torch.equal(new[ids],M) and torch.equal(q[ids],q[base])
            records["alpha_norm"]=dict(flipped=int((~feasible).sum()),clipped=int((upper!=uncapped).sum()),
                injected_norm=((upper-al).abs()*axis).flatten().tolist(),
                requested_norm=size.flatten().tolist(),
                after_cast_norm=(am.combine(upper,t[base],M).to(self.dtype).float()-
                    am.combine(al,t[base],M).to(self.dtype).float()).norm(dim=-1).flatten().tolist())
            runner.trace["removed"]=records
        # alpha is a temporary per-call tensor, not part of the model or shared cache.
        alpha[ids]=upper
        return ans

