"""CPU synthetic checks, no model weights, original questions, or server access."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
sys.path.append(str(Path(__file__).resolve().parents[1]/"R8"))
from types import SimpleNamespace as Obj
import math,torch
import torch.nn.functional as F
import a9math as am
import a9path as ap
import core9


class MockNet:
    def __init__(self,m,e):
        self.m=m
        self.engine=e
        self.config=Obj(text_config=None)
        self.embed=torch.randn(200,32)
        self.readout=torch.randn(32,200)
        self.readout[:,0]=0.

    def __call__(self,input_ids,position_ids,past_key_values,**kw):
        m=self.m
        state=past_key_values
        x=self.embed[input_ids]+position_ids.float()[:,:,None]*.005
        b,t,_=x.shape
        ctl=self.engine.functions["sdpa"]
        for i,owner in enumerate(m.rule["owner"]):
            q=F.normalize(x.view(b,t,4,8).transpose(1,2),dim=-1)
            if i==owner:
                k,v=q[:,:2],q[:,2:]
                if owner in state:
                    k,v=(torch.cat([prev,a],dim=2)for prev,a in zip(state[owner],(k,v)))
                state[owner]=(k,v)
            k,v=state[owner]
            z,_=ctl(m.mods[i],q,k,v,scaling=.6,dropout=0.)
            x=x+.123*z.reshape(b,t,-1)
        return Obj(logits=(x[:,-1:]@self.readout),past_key_values=state)


def original(mod,q,k,v,mask,**kw):
    h=q.size(1)//k.size(1)
    z=F.scaled_dot_product_attention(q,k.repeat_interleave(h,1),v.repeat_interleave(h,1),
                                     attn_mask=mask,scale=kw["scaling"],is_causal=False)
    return z.transpose(1,2).contiguous(),None


class Page:
    def __init__(self):
        self.N=13
        self.s=2
        self.start=15
        self.full=[tuple(torch.randn(1,2,self.start,8)for _ in range(2))for _ in range(15)]
        self.cache={}
        self._memo={}
        self.idx=5
        self.src='a'*64
        self.div=list(range(self.N))[::-1]
        gen=[i if i<15 else (14 if (i+1)%5==0 else 13)for i in range(35)]
        m=Obj(rule=dict(n=35,owner=gen,sources={"global":[4,9,14]},price=[64]*15,heads=2,tag='B',window=512),
              L=35,mods=[object()for _ in gen],ends=[201])
        m.layers={id(z):i for i,z in enumerate(m.mods)}
        m.answer=lambda ids:dict(ids=ids,text=str(ids[0]),eos=False)
        self.model=m
        self.meta={"config":{"cal":[[self.N if i in [4,9,14]else 2,16,16]for i in range(15)],
                      "qu33":[[self.N,3,3]for _ in range(15)], "qcredit":[[self.N,6,6]for _ in range(15)]}}

    def kv(self,i,config):
        pair=[]
        for j,b in enumerate(config):
            x=self.full[i][j]
            if (i,j,b)not in self.cache:
                y=x.clone()
                if b!=16:
                    y[:,:,self.s:]+=torch.randn_like(y[:,:,self.s:])/(b+.1)
                self.cache[i,j,b]=y
            pair.append(self.cache[i,j,b])
        return tuple(pair)

    def layout(self,table):
        return [self.kv(i,config)for i,config in enumerate(table)]

    def bank(self,name):
        if name in self._memo:
            return self._memo[name]
        result=[]
        for i,(n,b1,b2)in enumerate(self.meta['config'][name]):
            ids=list(range(self.s))+[j+self.s for j in sorted(self.div[:n])]
            result.append(tuple(v[:,:,ids]for v in self.kv(i,[b1,b2])))
        self._memo[name]=result
        return result

    def seq(self,turn,answer=None):
        return [7,11,12] if turn==0 else [7,11,12]+[int(t)for t in str(answer)]+[13,17,38]

    def histories(self):
        return [self.seq(0),self.seq(1,"108")]


def synthetic():
    p=Page()
    e=Obj(functions={},tr=Obj(DynamicCache=lambda **kw:{}),ORIG=original,SDPA=original)
    p.model.net=MockNet(p.model,e)
    return p,e


def basics():
    q=torch.randn(5,8,7,16)
    k,v=[torch.randn(5,2,27,16)for _ in range(2)]
    mask=torch.zeros(5,1,7,27)
    mask[:,:,:,-7:]=torch.full((7,7),-torch.inf).triu(1)
    mask[:,:,:,4::8]=-torch.inf
    alpha,t,m=am.partition(q,k,v,mask,2,20,.25)
    direct=original(None,q,k,v,mask,scaling=.25)[0]
    err=(direct-am.combine(alpha,t,m).transpose(1,2)).abs().max()
    assert float(err)<2.e-6
    print('partition',float(err))
    # A uniformly shifted logit vector should not move a KL or the geometry identity.
    teacher=torch.randn(257)
    z=torch.randn(4,257)
    z[3]=z[1]+z[2]-z[0]
    v=am.four(teacher,z)
    assert abs(v['R'])<1e-9 and abs(v['gamma']-v['G_KL'])<1e-9
    moved=am.four(teacher,z+torch.tensor([2.,-3.,5.,1.])[:,None])
    assert max(abs(v[k]-moved[k]) for k in ['R','gamma','g1'])<1.e-5
    mask0=am.masked_positions(266,torch.tensor([0,5,15]),24,1)
    assert mask0.flatten().tolist()==[290,285,275]
    # H vanishes on content shifts that only add one key or value offset to every row.
    u=q[:2,:,-1:];ks=k[:1,:,2:20].expand(2,-1,-1,-1)
    vs=torch.randn_like(ks)
    vs=vs[:1].expand(2,-1,-1,-1)
    a=am.visual(u,ks,vs,None,.25)
    b=am.visual(u,ks+torch.randn(1,2,1,16),vs+torch.randn(1,2,1,16),None,.25)
    assert (b[1]-b[0]-a[1]+a[0]).abs().max()<2.e-6
    print("four",v['identity_error'],"H offset invariance",float((b[1]-b[0]-a[1]+a[0]).abs().max()))
    # Actual endpoint dimensions and the problematic 32n+1 attention lengths. Reference is
    # a single FP64 softmax over text and image on the last valid query only.
    for heads,width,tokens in [(1,512,33),(1,512,65),(2,256,33)]:
        n=266 if heads==1 else 256
        s=5 if heads==1 else 6
        Q=(torch.randn(4,8,tokens,width)*.3).bfloat16()
        K,V=[torch.randn(4,heads,s+n+tokens,width).bfloat16() for _ in range(2)]
        M=torch.zeros(4,1,1,s+n+tokens,dtype=Q.dtype)
        M[1,:,:,s+n:s+n+7]=-torch.inf
        M[2,:,:,s:s+n:3]=-torch.inf
        M[3,:,:,s+16:s+n]=-torch.inf
        Q=Q[:,:,-1:]
        al,txt,mu=am.partition(Q,K,V,M,s,s+n,1.)
        y=am.combine(al,txt,mu)
        weights=Q.double()@K.double().repeat_interleave(8//heads,1).transpose(-1,-2)
        x=(weights+M.double()).softmax(-1)@V.double().repeat_interleave(8//heads,1)
        diff=float((x-y).abs().max())
        assert diff<.0002
        print("gqa",heads,width,tokens,diff)


def check_replay(z):
    names=[r["name"]for r in z["design"]["arms"]]
    for stage in ("first","fixed","own"):
        q=z.get(stage)
        if q is None:continue
        for i,action in enumerate(z["design"]["arms"]):
            if action["follow"]:
                j=names.index(action["follow"])
                assert q["input_hash"][i]==q["input_hash"][j] and q["fed_hash"][i]==q["fed_hash"][j]
        if stage=="own":
            assert q["width"]==z["fixed"]["width"] and not q["kl"]
        else:
            assert max(q["trace"]["query_checks"].values(),default=0.)==0


def check_locks(p,e):
    import a9locks,a9extra
    for key in ("N","X","W"):
        for mode in ["lock","remove"]+(["free"]if key=="N"else []):
            spec=a9locks.Lock(p,core9.TABLES[key],mode)
            out=ap.evaluate(spec,e,mode=="free",False,mode=="remove")
            check_replay(out)
            for stage in ("first","fixed"):
                a=out[stage]
                assert a["trace"]["local"]["early"]["gap"]<1.e-5
                assert max(y["identity_error"]for y in a["tables"].values())<1.e-7
                if mode=="remove":
                    u=a["trace"]["removed"]
                    for name in ["random","shuffle"]:
                        torch.testing.assert_close(torch.tensor(u[name]["injected_norm"]),
                                                   torch.tensor(u["remove"]["injected_norm"]),atol=1e-6,rtol=1e-4)
            print(key,mode,len(spec.rows),out["first"]["trace"]["local"]["early"]["gap"])
    for spec in (a9extra.CrossFree(p,[.5]*15),a9extra.FreeH(p,core9.TABLES["N"])):
        out=ap.evaluate(spec,e,True,False,False)
        check_replay(out)
        print("extension",type(spec).__name__,len(spec.rows))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(3090)
    p,e=synthetic()
    basics()
    for ver in ("qu33","qcredit"):
        plan=ap.Paths(p,ver)
        val=ap.evaluate(plan,e,True,False,False)
        assert val["own"]["donor_check"]
        check_replay(val)
        print(ver,len(plan.rows),val['first']['trace']['identity']['forward']['error'])
    # Test an independent copy of an unmodified recipient against the rolling controls.
    plan=ap.Paths(p,"qu33")
    runner=ap.Runner(plan,e,rolling=True)
    hist=p.histories()[0]
    _,r=runner.phase([hist]*runner.size,len(hist),True,same_history=True)
    assert r["answers"]["C"]==r["answers"]["self"]
    cross=ap.Cross(p,[.5]*15)
    for k in ("qu33","qcredit"):
        vals=cross.notes["non_S_bytes"]
        assert vals[k+"_lo"]<=vals[k]<=vals[k+"_hi"]
    check_replay(ap.evaluate(cross,e,False,False,True))
    plan=ap.Synthetic(p,core9.TABLES["N"])
    a=ap.evaluate(plan,e,True,False,False)
    print('A3',a['first']['trace']['same_source_H2'])
    check_replay(a)
    check_locks(p,e)
    print("PASS")


if __name__=="__main__":
    main()
