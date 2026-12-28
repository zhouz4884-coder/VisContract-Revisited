"""Equality of repeated FP32 reductions is strictly stronger than equality of their arguments."""
import torch,json,sys
from pathlib import Path
torch.manual_seed(2058)
def test(vocab,t):
    a=(torch.randn(14,t,vocab,device='cuda')*3).bfloat16().float()
    a[11]=a[2];a[12]=a[4];a[13]=a[1]
    def read(a):
        lp=a.log_softmax(-1)
        w=lp[0].exp()*(lp[0]-lp)
        kl=w.sum(-1)
        return lp,w,kl
    p,x,k=read(a);p2,x2,k2=read(a);assert torch.equal(a[11],a[2])
    def err(q):return float((q[11]-q[2]).abs().max())
    q=torch.stack([a[2],a[11]]).double();r=a[0].double().log_softmax(-1)
    ref=(r.exp()*(r-q.log_softmax(-1))).sum(-1)
    return dict(vocab=vocab,t=t,logits=err(a),log_softmax=err(p),product=err(x),kl=err(k),
          max_err_to_double=float((k[[2,11]]-ref).abs().max()),fp64=float((ref[0]-ref[1]).abs().max()),
          repeat=bool(torch.equal(k,k2)))
if __name__=='__main__':
    z=dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),tests=[test(v,t)for v in [151674,151680] for t in [1,2,3,4]])
    with open(sys.argv[1],'x')as f:json.dump(z,f,indent=1)
    for x in z['tests']:print(*x.values())