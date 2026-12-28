"""First-layer equivalence checks for the 33-token outlier. All interventions are on existing R6 inputs."""
from pathlib import Path
import sys,os,time,math,json,torch
import engine3 as e
from engine3 import ORIG,Model,Read,write,digest
def case(m,rec):
    p=m.capture(rec,True);p.check()
    f,idx,end=m.prepare(rec);n=p.suffix.size(1)
    logs={};hooks=[];trace={};branch=None
    def save(name,x,dim=1):
        if x.shape[dim]>=n:logs.setdefault(branch,{})[name]=x.narrow(dim,x.shape[dim]-n,n).clone().float()
    def probe(name):
        def cb(mod,args,out):save(name,out if torch.is_tensor(out)else out[0])
        return cb
    layer=m.lm.layers[0]
    for name,mod in [('att',layer.self_attn),('norm',layer.input_layernorm),('mlp',layer.mlp),('proj',layer.per_layer_projection),('x0',layer)]:
        hooks.append(mod.register_forward_hook(probe(name)))
    def inp(mod,args,kw):
        v=args[1] if len(args)>1 else kw['per_layer_input']
        save('ple',v)
    hooks.append(layer.register_forward_pre_hook(inp,with_kwargs=True))
    def record(mod,q,k,v,mask,*a,**kw):
        if m.layers.get(id(mod))!=0:return ORIG(mod,q,k,v,mask,*a,**kw)
        save('q0',q,2);save('k0',k,2);save('v0',v,2)
        z,w=ORIG(mod,q,k,v,mask,*a,**kw)
        save('sdpa',z)
        if q.size(2)>=n:
            h=k.shape[1];g=q.size(1)//h
            Q=q[0,:,-n:].float().reshape(h,g*n,-1)
            log=(Q@k[0].float().transpose(-1,-2))*kw['scaling']
            log=log.view(q.size(1),n,-1)
            dmask=torch.zeros_like(log)
            dmask[:,:,-n:]=torch.full((n,n),-torch.inf,dtype=torch.float32,device='cuda').triu_(1)
            oracle=((log+dmask).softmax(-1).reshape(h,g*n,-1)@v[0].float()).view(q.size(1),n,-1).transpose(0,1)
            trace[branch]=dict(explicit_error=(z[0,-n:].float()-oracle).abs().amax((1,2)).tolist())
        return z,w
    def full(mod,q,k,v,attention_mask=None,**kw):return record(mod,q,k,v,attention_mask,**kw)
    try:
        branch='original';e.functions['sdpa']=full
        baseline=m.net(**f,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
        assert torch.equal(p.native_score,baseline)
        e.functions['sdpa']=ORIG
        branch='split';e.ORIG=record
        cut=Read(p,[[]]).forward(p.suffix)[0][0,-1]
        branch='chunk'
        ctl=Read(p,[[]]);a,prev=ctl.forward(p.suffix[:,:16])
        chunk=ctl.forward(p.suffix[:,16:],prev,16)[0][0,-1]
        branch='future';fut=torch.cat([p.suffix,p.suffix[:,:1]],1)
        alt=Read(p,[[]]).forward(fut,last=2)[0][0,-2]
    finally:
        e.ORIG=ORIG;e.functions['sdpa']=ORIG
        for h in hooks:h.remove()
    report={}
    for k,x in logs['original'].items():
        z=logs['split'][k]
        ax=2 if k in ('q0','k0','v0')else 1
        delta=(x-z).abs().transpose(ax,1).reshape(1,n,-1).amax(-1).flatten()
        report[k]=dict(max=float(delta.max()),at=int(delta.argmax()),last=float(delta[-1]))
    def cmp(x):
        u=baseline.double();v=x.double()
        return dict(top=int(x.argmax()),kl=float((u.softmax(-1)*(u.log_softmax(-1)-v.log_softmax(-1))).sum()))
    return dict(qid=rec['qid'],src=rec['source'],n=n,base=cmp(baseline),cut=cmp(cut),chunk=cmp(chunk),future=cmp(alt),drift=report,sdpa=trace)
@torch.inference_mode()
def main():
    job,tag=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    m=Model(tag)
    write(d/'env.json',dict(**m.env,argv=sys.argv,script=digest(__file__)))
    for j,ix in enumerate([0,1,19,40]):
        r=next(e.iterate('doc',ix,ix+1))
        ans=case(m,r)
        write(d/f'i{j:04d}.json',ans)
        print(ix,ans['n'],[ans[k]['kl']for k in ['cut','chunk','future']],{k:round(v['max'],5)for k,v in ans['drift'].items()},flush=True)
    print('completed',4)
if __name__=='__main__':main()