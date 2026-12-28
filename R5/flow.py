"""Decompose the forward interaction with exact fixed output directions.
A residual contribution is a state difference measured before or after the corresponding add.
No gradients, no across-vocabulary weight duplication, no text history changes.
"""
from pathlib import Path
import time,sys,os,json,math,torch
import adapters as ad,scan
from adapters import t,b,a,write,sha
def value(args):
    return args[0] if args else None
def mixed(q):
    return (q[4]-q[2])-(q[3]-q[1])
def forward(net,u,pair):
    A,B=map(lambda i:1<<i,pair)
    plan=[('bf',0),('full',0),('10',A),('01',B),('11',A|B),('dup',0)]
    ctl=scan.Ctrl(net,u,plan)
    lm=net.model.language_model;T=len(u['ctl']['teacher'])
    seq=[None]*(net.L*2+1);hooks=[]
    def record(i):
        def hook(_,args):
            seq[i]=args[0][:,-T:].float()
        return hook
    for idx,ly in enumerate(lm.layers):
        hooks += [ly.input_layernorm.register_forward_pre_hook(record(2*idx))]
        mid=getattr(ly,'pre_feedforward_layernorm',None)
        if mid is None:mid=ly.post_attention_layernorm
        hooks.append(mid.register_forward_pre_hook(record(2*idx+1)))
    hooks.append(lm.norm.register_forward_pre_hook(record(-1)))
    try:z=ad.forward(net,u['pos'],u['inputs'],ctl,len(plan),T)
    finally:
        for h in hooks:h.remove()
    assert torch.equal(z[1],z[-1])
    assert all(v is not None for v in seq)
    h=seq[-1]
    e=getattr(lm.norm,'variance_epsilon',getattr(lm.norm,'eps',1e-6))
    denom=torch.sqrt(h.square().mean(-1)+e)
    gamma=lm.norm.weight.float()+(1. if net.config.text_config.model_type in ('gemma','gemma3_text') else 0.)
    W=net.lm_head.weight
    assert net.lm_head.bias is None
    y=z[0].topk(2,dim=-1).indices
    p=z[0].softmax(-1);lr=z.log_softmax(-1)
    kl=(p*(lr[0]-lr)).sum(-1)
    star=z[2]+z[3]-z[1];ls=star.log_softmax(-1)
    curvature=kl[1]-kl[2]-kl[3]+(p*(lr[0]-ls)).sum(-1)
    breg=(ls.exp()*(ls-lr[4])).sum(-1)
    # Two fixed directions: softmax gradient at additive logits, and the negative of the teacher's top-two margin.
    dirs=ls.exp()-p
    dp=torch.zeros((T,h.shape[-1]),device='cuda',dtype=torch.float32)
    for start in range(0,W.size(0),8192):dp.addmm_(dirs[:,start:start+8192],W[start:start+8192].float())
    basis=torch.stack([dp,(W[y[:,1]]-W[y[:,0]]).float()])*gamma
    # Second mixed residual has no earlier-than-B term other than numerical noise.
    D=torch.stack([mixed(q) for q in seq])
    split=D[1:]-D[:-1]
    b0=pair[1]*net.group
    early_error=float(D[:2*b0+1].abs().max())
    assert early_error<1e-5
    fixed=torch.einsum('ltd,qtd->qlt',split,basis)/denom[1][None,None,:]
    norm=mixed(h*(denom.reciprocal()-denom[1:2].reciprocal())[:,:,None])
    scale=torch.einsum('td,qtd->qt',norm,basis)
    gap=mixed(z)
    truth=torch.stack([(gap*dirs).sum(-1),gap.gather(-1,y[:,1:2]).squeeze(-1)-gap.gather(-1,y[:,0:1]).squeeze(-1)])
    eps=truth-scale-fixed.sum(1)
    E=mixed(kl)
    assert float((E-curvature-breg-truth[0]).abs().max())<.002
    result=dict(early_max=early_error,interaction=E.tolist(),curvature=curvature.tolist(),Bregman=breg.tolist(),terms={})
    for j,name in enumerate(['aligned','minus_margin']):
        comp=fixed[j].reshape(net.L,2,T)
        vals=dict(whole=truth[j],attention=comp[:,0].sum(0),mlp=comp[:,1].sum(0),norm=scale[j],residual=eps[j],
              at_B=comp[b0:b0+net.group].sum((0,1)),later=comp[b0+net.group:].sum((0,1)))
        result['terms'][name]={k:arr.tolist() for k,arr in vals.items()}
        result['terms'][name]['att_mlp_by_layer']=comp.mean(-1).tolist()
    return result
@torch.inference_mode()
def main():
    job,name,folder=sys.argv[1:4];d=Path(job);d.mkdir(exist_ok=False)
    cfg=Path(folder)/'choice.json';rule=json.loads(cfg.read_text())
    net,proc=ad.load(name);st=time.time()
    settings=os.getenv('R5_FLOW','doc:27,text:24,chart:32').split(',')
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,pair=rule['pairs']['proposed'],script=sha(__file__),sets=settings,
         choice=sha(cfg),scanner=sha(scan.__file__),norm=type(net.model.language_model.norm).__name__))
    j=0
    for v in settings:
        tag,num=v.split(':')
        for r in ad.iterate(tag,0,int(num)):
            u=scan.pre(net,proc,r,4,r['idx']==0)
            a=forward(net,u,rule['pairs']['proposed'])
            a.update(qid=r['qid'],src=r['src'],set=tag)
            write(d/f'i{j:04d}.json',a);j+=1
            print(j,tag,round(time.time()-st,1),flush=True)
    print('completed',j)
if __name__=='__main__':main()
