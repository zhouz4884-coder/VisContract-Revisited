"""Independent last-query, same-prefix crossed scores and same-position local patches."""
from forward17 import *
import geo17
def capture(o,keep,buf):
    def call(e,mod,j,q,k,v,mask,kw,out,w):
        if keep!='all' and j!=keep:return out
        assert q.size(2)==1 and q.size(0)==18 and not kw.get('softcap')
        # q and keys are post-normalization, post-RoPE.
        mass=w[:,:,0,o.pos].float().sum(-1).unflatten(0,(6,3))
        buf[j]=(q[:,:,0].unflatten(0,(6,3)).clone(),mass,float(mod.scaling))
        return out
    return call
def k_at(m,ck,j,pos):
    k=ck[m.owners[j]][0][:,:,pos,:]
    return k.repeat_interleave(m.lm.layers[j].self_attn.num_key_value_groups,dim=1)
def roworder(q):
    return torch.stack([q[r,list(p)] for r,p in enumerate(P)])
def writer_order(f):
    return [next(i for i,w in enumerate(P) if tuple((a-f+3)%3 for a in w)==d) for d in P]
def choose(e,o,ref,donor,cap):
    ids=torch.tensor([p.index(o.x['focus']-3)for p in P],device='cuda')
    out=[]
    for j,(qs,mass,scale)in cap.items():
        k=k_at(e.m,donor,j,o.pos[o.x['focus']]).double()
        means=torch.stack([k[ids==i].mean(0)for i in range(3)])
        q=roworder(qs).double()
        gain=scale*((q-q.mean(1,keepdim=True))*(means-means.mean(0))).sum(-1).sum(1)/2
        out.append(torch.stack((gain,mass.mean(1),gain*mass.mean(1)),dim=-1).mean(0).tolist())
    return out
def geometry(e,o,ref,donor,cap,actual,sel):
    j=sel['layer'];q0,mp,s=cap[j];f=o.x['focus']
    perm=writer_order(f-3)
    refq=roworder(q0)[:,None].expand(-1,6,-1,-1,-1)
    query=torch.stack([actual[r][j][0][:,list(P[r])]for r in range(6)])[:,perm]
    kr=k_at(e.m,ref,j,o.pos[f])[:,None].expand(-1,6,-1,-1)
    kd=k_at(e.m,donor,j,o.pos[f])[None,perm].expand(6,-1,-1,-1)
    anchor=k_at(e.m,ref,j,o.pos[0])[:,None].expand(-1,6,-1,-1)
    gg=geo17.align(refq,query,kr,kd,anchor,s)
    ret={k:geo17.summarize_align(gg,sel[k])for k in ('heads','control')}
    for v in ret.values():assert v['ok'],v
    # No pooling of different heads or parents in the rank test.
    return ret
def edit(o,source,sel,mode,r,buf):
    def call(e,mod,j,q,k,v,mask,kw,out,w):
        if j!=sel['layer']:return out
        expand=lambda x:x.repeat_interleave(mod.num_key_value_groups,dim=1)
        assert q.shape[2]==1 and not kw.get('softcap')
        k=expand(k);v=expand(v)
        L=(q@k.transpose(-1,-2))*mod.scaling
        if mask is not None:L=L+mask[...,:k.size(2)]
        assert torch.equal(L.softmax(-1,dtype=torch.float32).to(w.dtype),w)
        alt=k_at(e.m,source,j,o.pos[o.x['focus']]).repeat_interleave(3,0)
        if mode=='same':alt=k[:,:,o.pos[o.x['focus']]]
        wrong=None
        if mode.endswith('wrong'):
            swap=[P[r][(P[r].index(i)+1)%3] for i in range(3)]
            wrong=(torch.arange(6,device='cuda')[:,None]*3+torch.tensor(swap,device='cuda')).flatten()
        a,b=(sel['control'],sel['heads'])if mode.endswith('ctrl') else (sel['heads'],None)
        update,diag=geo17.patch(q,k,v,L,w,alt,o.pos[o.x['focus']],o.pos,mod.scaling,
                'fixed'if mode.endswith('fixed')else'free',a,perm=wrong,source_heads=b)
        rec=geo17.summarize_patch(diag)
        assert rec['ok'],rec
        buf.append(rec)
        return (out.float()+update[:,None]).to(out.dtype)
    return call
