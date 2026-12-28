"""Paired signed Fisher probes with all tokens, attention heads and physical readers kept distinct."""
from pathlib import Path
import torch,numpy as np,sys,json,math,time,hashlib
import engine4 as e,visual as visual,quant,low_plan as lp
from engine4 import Model,Read,digest,write
class Experiment(Read):
    def __init__(self,p):
        super().__init__(p,[[]]);self.delta=[];self.inject=[];self.conditional=[];self.total=[];self.error=[]
    @torch.no_grad()
    def frozen(self,i,q,k,v,scale,output):
        p=self.p;owner=p.model.rule['owner'][i];pk,pv=p.blocks[i]
        ns=k.size(1);H,T,D=q.shape[1:];g=H//ns;s=p.end-p.n
        Q=q[0].float().reshape(ns,g*T,D)*scale
        K=pk[0,:,s:].float();V=pv[0,:,s:].float()
        textK=torch.cat((pk[:,:,:s],k),2)[0].float()
        textV=torch.cat((pv[:,:,:s],v),2)[0].float()
        word=Q@textK.transpose(-1,-2)
        word[:,:,-T:]+=torch.full((T,T),-torch.inf,device=q.device).triu_(1).repeat(g,1)
        t=word.softmax(-1)@textV
        logz=word.logsumexp(-1,keepdim=True)
        r=Q@K.transpose(-1,-2)
        alpha=(r.logsumexp(-1,keepdim=True)-logz).sigmoid()
        m=r.softmax(-1)@V;y=t+alpha*(m-t)
        self.error.append((y-output[0].transpose(0,1).float().reshape(ns,g*T,D)).abs().amax())
        ix=p.keep-s
        logits=r.index_select(-1,ix)+float(torch.tensor(math.log(p.n/p.m),dtype=e.DT))
        ms=logits.softmax(-1)@V.index_select(1,ix)
        dropped=(logits.logsumexp(-1,keepdim=True)-logz).sigmoid()*(ms-t)+t-y
        variants=[]
        for side,w in enumerate((pk,pv)):
            data=quant.prepare(w[:,:,s:],owner,side)
            variants.append(torch.stack([quant.encode(data,owner,side,b)[0].float()for b in range(1,6)]))
        K2,V2=variants
        r2=Q@K2.transpose(-1,-2)
        a=(r2.logsumexp(-1,keepdim=True)-logz).sigmoid()
        m2=r2.softmax(-1)[:,None]@V2[None,:]
        delta=(a[:,None]*(m2-t)+t-y).flatten(0,1)
        sq=lambda q:q.square().sum(-1).mean((-1,-2)).reshape(-1)
        self.conditional.append(torch.cat((sq(alpha*(ms-m)),sq(alpha*(m2-m)))))
        self.total.append(torch.cat((sq(dropped),sq(delta))))
        # Use low storage precision for the finite differences and FP32 dot products.
        self.delta.append(delta.bfloat16().reshape(25,H,T,D).transpose(1,2).contiguous().view(25,-1))
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        y,w=super().__call__(mod,q,k,v,attention_mask,**kw)
        i=self.p.model.layers.get(id(mod))
        if i is None:return y,w
        assert i==len(self.inject)
        self.frozen(i,q,k,v,kw['scaling'],y)
        z=torch.zeros_like(y,requires_grad=True);self.inject.append(z)
        return y+z,w
def train(m,idx,row):
    with torch.no_grad():
        p=m.capture(row);p.check()
        ans=Read(p,[[]]).generate()[1][0];hist=ans['ids'][:4]
        if len(hist)<4 and ans['eos']:hist=hist+[m.ends[0]]
        x=torch.cat([p.suffix,p.suffix.new_tensor([hist[:-1]])],1);T=len(hist)
        base=Read(p,[[]]).forward(x,last=T)[0]
    assert x.size(1)<65
    ctl=Experiment(p);z,cache=ctl.forward(x,last=T)
    assert torch.equal(z,base)and len(ctl.inject)==len(ctl.delta)==m.L
    prob=z.detach().float().softmax(-1)
    gen=torch.Generator(device=z.device).manual_seed(812281700+idx)
    probes=[];checks=[]
    for i in range(8):
        rand=torch.randint(0,2,prob.shape,device=z.device,dtype=torch.int32,generator=gen).float()*2-1
        x0=prob.sqrt()*rand
        t=x0-prob*x0.sum(-1,keepdim=True)
        checks.append(t.sum(-1).abs().amax())
        grads=torch.autograd.grad(z,ctl.inject,grad_outputs=t,retain_graph=i!=7)
        with torch.no_grad():
            dots=torch.stack([change.float()@g.reshape(-1).float()for g,change in zip(grads,ctl.delta)])
            probes.append(dots)
    probes=torch.stack(probes,1);assert torch.isfinite(probes).all() and probes.abs().sum()>0
    cond=torch.stack(ctl.conditional);total=torch.stack(ctl.total)
    assert torch.isfinite(cond).all() and torch.isfinite(total).all()
    return dict(src=p.src,qid=row['qid'],T=T,length=x.size(1),probe=probes.tolist(),cond=cond.tolist(),total=total.tolist(),
        zero_sum=float(torch.stack(checks).max()),base_diff=[float(v)for v in torch.stack(ctl.error)])
def calibrate(m):
    real=json.loads(visual.origin(m.tag).read_bytes());refs=[];t=time.time()
    for i,row in enumerate(e.iterate('dev',0,12)):
        refs.append(train(m,i,row))
        print('fit',i+1,round(time.time()-t,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
    plan,obj=lp.score(m.rule,real,refs)
    return dict(cal=refs,layouts=plan,risks=obj,origin=digest(visual.origin(m.tag)),training_s=time.time()-t)
if __name__=='__main__':
    job,tag=sys.argv[1:];m=Model(tag)
    print('start',job)
    out=calibrate(m)
    write(job+'.json',dict(**out,env=m.env))
    print('completed',12)