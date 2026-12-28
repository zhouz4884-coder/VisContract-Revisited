"""Loss of image access at fixed 4-layer blocks. Mass controls are expensive diagnostics only."""
import thinstore as t, math,sys,time
from pathlib import Path
from bank import torch,DT,write,sha
import torch.nn.functional as F
class Probe:
    def __init__(self,p):
        self.p=p;self.pre=True;self.ob=[];self.masks={};self.h={}
    def record_hidden(self,i):
        def f(m,inputs,kwargs):
            if self.pre:
                h=kwargs.get('hidden_states',inputs[0] if inputs else None)
                self.h[i]=h[0].float().norm(dim=-1)
        return f
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx
        # reference, no image, mass only, exact mass+unweighted mean V, duplicate
        block=i//4;R=1+block;Z=8+block;U=15+block;p=self.p
        bs,H,L,D=q.shape;A,B=p.get(i);G,N,_=A.shape;g=H//G
        kt=torch.cat([p.kt[i][None].expand(bs,-1,-1,-1),k],2)
        vt=torch.cat([p.vt[i][None].expand(bs,-1,-1,-1),v],2)
        K=torch.cat([A[None].expand(bs,-1,-1,-1),kt],2)
        V=torch.cat([B[None].expand(bs,-1,-1,-1),vt],2)
        tag=(L,K.shape[2],R)
        if tag not in self.masks:self.masks[tag]=t.mk_mask(bs,L,K.shape[2],[(R,0,N)])
        mask=self.masks[tag]
        V[Z,:,:N]=0
        V[U,:,:N]=B.float().mean(1,keepdim=True).to(DT)
        o=t.ORIG(mod,q,K,V,mask,**kw)
        if self.pre:
            def split(X):return X[0].float().unsqueeze(1)
            logits=(q[0].float().reshape(G,g,L,D)@split(K).transpose(-1,-2))*kw['scaling']+mask[:1].float()
            a=logits.softmax(-1)
            Av,At=a[...,:N],a[...,N:]
            pvis=Av.sum(-1,keepdim=True)
            tonly=logits[...,N:].softmax(-1)@split(vt)
            vis=Av@B.float()[:,None]
            allread=vis+At@split(vt)
            d=vis-pvis*tonly
            err=(allread-tonly-d).abs().max()
            h=self.h[i].clamp_min(1e-8)
            def out(x):return x.reshape(H,L,D).transpose(0,1).reshape(L,H*D)
            avg=pvis*B.float().mean(1)[:,None,None,:]
            yy=torch.cat([out(r) for r in (d,allread,vis,vis-avg,-pvis*tonly)],0)
            # Project in FP32 from original stored weights; linear difference has no bias.
            dz,y,cont,detail,denom=F.linear(yy,mod.o_proj.weight.float()).chunk(5)
            def sz(u):return u.norm(dim=-1)/h
            def av(x):return x.flatten(0,1).mean(0).reshape(L)
            cond=logits[...,:N].softmax(-1)
            quality=(out(allread)-o[0][0].float().reshape(L,-1)).norm()/out(allread).norm().clamp_min(1e-8)
            obs=dict(mass=av(pvis),maxprob=av(Av.amax(-1)),concentration=av(cond.square().sum(-1)),maxconditional=av(cond.amax(-1)),
                relative_d=sz(dz),before=out(d).norm(dim=-1),relative_out=sz(y),content=sz(cont),detail=sz(detail),
                normalization=sz(denom),cancellation=dz.norm(dim=-1)/(cont.norm(dim=-1)+denom.norm(dim=-1)).clamp_min(1e-9),
                ratio=dz.norm(dim=-1)/y.norm(dim=-1).clamp_min(1e-8),relative_raw=out(d).norm(dim=-1)/out(allread).norm(dim=-1).clamp_min(1e-8))
            self.keys=['identity_max','sdpa_rel']+[s+suffix for s in obs for suffix in ('','_last','_max')]
            self.ob.append(torch.stack([err,quality]+[a for s in obs.values() for a in (s.mean(),s[-1],s.max())]))
        return o
@torch.inference_mode()
def main():
    out,src,qs,style=sys.argv[1:]
    d=Path(out);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),engine=t.sha(t.__file__),script=t.sha(__file__),argv=sys.argv))
    start=time.time();tk,net=t.init();print('loaded',time.time()-start,flush=True)
    arms=['ref']+[n+str(i) for n in ('skip','mass','mean') for i in range(7)]+['repeat']
    rows=t.questions(qs)
    for j,row in enumerate(rows):
        f=Path(src)/f"{row['index']:03d}_2g64.bin"
        page=t.Page(f);allrows=[]
        for u in row['qs']:
            inp=t.suffix(tk,u['q'],style)
            prob=Probe(page)
            handles=[l.register_forward_pre_hook(prob.record_hidden(i),with_kwargs=True) for i,l in enumerate(net.model.language_model.layers)]
            try:pred,lg=t.forward(net,tk,page,inp,arms,prob)
            finally:
                for z in handles:z.remove()
            assert torch.equal(lg[0],lg[-1]) and pred['ref']==pred['repeat']
            logp=lg.log_softmax(-1)
            kl=(logp[0].exp()*(logp[0]-logp)).sum(-1).clamp_min(0)
            assert len(prob.ob)==28
            ob=torch.stack(prob.ob)
            assert torch.isfinite(ob).all() and ob[:,0].max()<.001
            allrows.append(dict(key=u['id'],output=pred,first_kl=dict(zip(arms,kl.tolist())),
                                telemetry=[dict(zip(prob.keys,x)) for x in ob.tolist()]))
        write(d/f'i{j:04d}.json',dict(id=row['id'],index=j,sha=sha(f),N=page.n,B=page.B,bytes=page.length,rows=allrows))
        print(j+1,round(time.time()-start,1),flush=True)
    print('completed',len(rows))
if __name__=='__main__':main()
