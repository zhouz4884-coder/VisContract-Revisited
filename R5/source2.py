"""Differentiating interaction introduced at a residual update from propagation of an upstream interaction.
Extra branches are diagnostics only, not part of serving."""
from pathlib import Path
import time,os,json,math,sys,torch
import family6,adapters3 as ad,scan
from adapters3 import write,sha
def intervene(net,u,pair):
    i,j=pair;a=1<<i;b=1<<j;ab=a|b
    labels=['bf','00','10','01','11','star','noA','noM','both','dup11','dup00']
    spec=list(zip(labels,[0,0,a,b,ab,ab,ab,ab,ab,ab,0]))
    ctl=scan.Ctrl(net,u,spec);lm=net.model.language_model
    hooks=[];log=[];roundoff=[];count=len(spec);T=len(u['ctl']['teacher'])
    def hook_at(step):
        def before(layer,args):
            # All tensors are fresh hidden states and the residual alias must see the same changes.
            x=args[0]
            assert x.size(0)==count and len(log)==step
            add=(x[2].float()-x[1].float()+x[3].float()).to(x.dtype)
            if step<=2*j*net.group:
                # Before entering B, branch 01 is identical to 00, and branch 11 is identical to 10.
                # Verify the identity directly instead of mixing two very different magnitudes.
                roundoff.append(torch.stack([(x[3]-x[1]).abs().amax().float(),(x[4]-x[2]).abs().amax().float(),(x[2]-add).abs().amax().float()]))
                add=x[2].clone()
            r=x[5].float()-add.float()
            if step>0:
                branch=6 if (step-1)%2==0 else 7
                for k in (branch,8):x[k].copy_((x[k].float()-r).to(x.dtype))
            x[5].copy_(add)
            mx=lambda y:y.float().abs().amax()
            log.append(torch.stack([mx(r),mx(x[8]-add),mx(x[9]-x[4]),mx(x[10]-x[1]),
                             mx(x[4]-add),r.square().mean().sqrt(),(x[4].float()-add.float()).square().mean().sqrt()]))
        return before
    for idx,layer in enumerate(lm.layers):
        a0=layer.input_layernorm
        m0=getattr(layer,'pre_feedforward_layernorm',None)
        if m0 is None:m0=layer.post_attention_layernorm
        hooks.extend([a0.register_forward_pre_hook(hook_at(2*idx)),m0.register_forward_pre_hook(hook_at(2*idx+1))])
    hooks.append(lm.norm.register_forward_pre_hook(hook_at(net.L*2)))
    try:z=ad.forward(net,u['pos'],u['inputs'],ctl,count,T)
    finally:
        for h in hooks:h.remove()
    assert len(log)==2*net.L+1
    rec=torch.stack(log);max_ctl=rec[:,1:4].amax().item();early=rec[:1+2*j*net.group,[0,4]].amax().item()
    assert max_ctl==0 and early==0,(max_ctl,early)
    assert torch.equal(z[4],z[9]) and torch.equal(z[1],z[10]) and torch.equal(z[5],z[8])
    z_add=z[2]-z[1]+z[3]
    z=torch.cat((z,z_add[None]),0);lp=z.log_softmax(-1)
    kl=((lp[0]-lp)*lp[0].exp()).sum(-1)
    parent=z[0].topk(2,-1).indices
    mg=z.gather(-1,parent.expand(z.size(0),-1,-1))
    s=mg[...,1]-mg[...,0]
    def parts(x):
        joint=x[4];a=x[6];m=x[7];both=x[8]
        base=x[2]+x[3]-x[1];e=joint-base;curv=x[-1]-base
        att=.5*((joint-a)+(m-both));mlp=.5*((joint-m)+(a-both));norm=both-x[-1]
        assert (e-curv-att-mlp-norm).abs().max()<.0003
        return dict(E=e.tolist(),score=curv.tolist(),mlp=mlp.tolist(),att=att.tolist(),norm=norm.tolist(),
                  natural=joint.tolist(),noA=a.tolist(),noM=m.tolist(),none=both.tolist(),
                  delA=(joint-a).tolist(),delM=(joint-m).tolist(),joint=(joint-a-m+both).tolist())
    original=torch.stack(roundoff).amax(dim=0)
    assert original[:2].max().item()==0
    return dict(primary_early=original[:2].tolist(),cancellation=original[-1].item(),kl=parts(kl),minus_margin=parts(s),teacher_match=z[0].argmax(-1).tolist()==u['ctl']['teacher'],
         ctl=max_ctl,early=early,rms=rec[1:,5:].tolist(),T=T)
@torch.inference_mode()
def main():
    job,name,cal=sys.argv[1:4];dest=Path(job);dest.mkdir(exist_ok=False)
    rule=Path(cal)/'choice.json';pair=json.loads(rule.read_bytes())['pairs']['proposed']
    net,proc=ad.load(name);st=time.time();j=0
    settings=os.getenv('R5_SOURCE','doc:27,text:24,chart:32').split(',')
    write(dest/'env.json',dict(**ad.identity(net),argv=sys.argv,pair=pair,script=sha(__file__),choice=sha(rule),scan=sha(scan.__file__),sets=settings))
    for w in settings:
        label,n=w.split(':')
        for r in ad.iterate(label,0,int(n)):
            u=scan.pre(net,proc,r,4,r['idx']==0)
            report=intervene(net,u,pair)
            if r['idx']==0:assert report==intervene(net,u,pair)
            report.update(qid=r['qid'],set=label,src=r['src'],index=r['idx'])
            write(dest/f'i{j:04d}.json',report);j+=1
            print(j,label,round(time.time()-st,2),flush=True)
            del u
    print('completed',j)
if __name__=='__main__':main()