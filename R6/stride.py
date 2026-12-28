"""Synthetic attention-level repeatability; no model weights, prompts, or task outputs involved."""
from pathlib import Path
import torch,numpy as np,sys,json,hashlib
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
def test(q,k,v,mask,style):
    B,H,T,D=q.shape;h=k.size(1);g=H//h
    S=k.size(2)
    act=q.double().reshape(h,g*T,D)@k[0].double().transpose(-1,-2)/D**.5
    p=(act.view(H,T,S)+mask[0].double()).softmax(-1)
    y=(p.view(h,g*T,S)@v[0].double()).view(1,H,T,D)
    a=k.repeat_interleave(g,1);b=v.repeat_interleave(g,1)
    if style=='expand':
        a=k[:,:,None].expand(-1,-1,g,-1,-1).reshape(B,H,S,D)
        b=v[:,:,None].expand(-1,-1,g,-1,-1).reshape(B,H,S,D)
    def normal():
        return F.scaled_dot_product_attention(q,a,b,mask,dropout_p=0.,is_causal=False)
    results={}
    z=normal()
    assert torch.equal(z,normal())
    with sdpa_kernel(backends=[SDPBackend.MATH]):fallback=normal()
    for name,u in [('default',z),('math',fallback)]:
        e=(u.double()-y).abs().amax((0,1,3))
        results[name]=[e.max().item(),e[-1].item(),int(e.argmax())]
    return results
torch.manual_seed(61228)
out=[]
for dt in [torch.float32,torch.bfloat16]:
    for d,h in [(256,1),(256,2),(512,1),(128,8)]:
        for t in [16,17,31,32,33,34,35,63,64,65]:
            for n in [256,268,271]:
                q=torch.randn(1,t,8,d,device='cuda',dtype=dt).transpose(1,2)
                k,v=[torch.randn(1,h,t+n,d,device='cuda',dtype=dt)for _ in range(2)]
                mask=torch.zeros(1,1,t,t+n,device='cuda',dtype=dt)
                mask[:,:,:,-t:]=torch.full((t,t),-torch.inf,device='cuda',dtype=dt).triu_(1)
                for style in ['contiguous','expand']:
                    out.append(dict(dtype=str(dt),width=d,h=h,n=n,t=t,style=style,**test(q,k,v,mask,style)))
r=dict(gpu=torch.cuda.get_device_name(),version=torch.__version__,cuda=torch.version.cuda,rows=out)
with open('strides_checked.json','x')as f:json.dump(r,f)
print('completed',len(out),max(v['default'][0] for v in out),max(v['math'][0]for v in out))
