"""One rotated scalar quantizer for all arms. Dequantization needs only the materialized bytes."""
import torch,numpy as np,functools,math
from bits import codebook,bitpack,bitread
@functools.lru_cache(None)
def rotation(d,ix,side,dev):
    assert d in (256,512)
    a=np.ones((1,1),np.float32)
    while len(a)<d:a=np.vstack((np.hstack((a,a)),np.hstack((a,-a))))
    rng=np.random.default_rng(81228+1009*ix+side)
    signs=rng.choice([-1.,1.],d)
    return torch.tensor((signs[:,None]*a)/math.sqrt(d),device=dev,dtype=torch.float32)
@functools.lru_cache(None)
def centers(b,dev):
    x=torch.as_tensor(codebook(b),device=dev)
    return x,((x[1:]+x[:-1])/2).contiguous()
def pack(x):return x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
def prepare(x,i,side):
    assert x.ndim==4 and x.size(0)==1
    mean=x.float().mean(-2,keepdim=True).to(torch.bfloat16)
    v=(x.float()-mean.float())@rotation(x.size(-1),i,side,x.device)
    t=v/(v.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-12))
    return mean,v,t
def encode(src,i,side,b,blob=False):
    mean,v,t=src
    values,thresholds=centers(b,v.device)
    ids=torch.bucketize(t,thresholds,out_int32=True)
    h=values[ids];c=((h*v).sum(-1,keepdim=True)/h.square().sum(-1,keepdim=True).clamp_min(1e-12)).half()
    if blob:
        data=pack(mean)+pack(c)+bitpack(ids.byte().cpu().numpy(),b)
        assert len(data)==mean.numel()*2+c.numel()*2+t.numel()*b//8
        return data
    return restore(h,c,mean,i,side)
def restore(values,gain,mu,i,side):
    R=rotation(values.size(-1),i,side,mu.device)
    return ((values*gain.float())@R.T+mu.float()).bfloat16()
def decode(buf,i,side,b,h,n,d,device):
    j=h*d*2;t=j+2*h*n
    assert len(buf)==t+h*n*d*b//8
    mu=torch.frombuffer(bytearray(buf[:j]),dtype=torch.bfloat16).reshape(1,h,1,d).to(device)
    gain=torch.frombuffer(bytearray(buf[j:t]),dtype=torch.float16).reshape(1,h,n,1).to(device)
    ids=torch.tensor(bitread(buf[t:],b),device=device).int().reshape(1,h,n,d)
    return restore(centers(b,mu.device)[0][ids],gain,mu,i,side)
def rate(d,h,n,b):return h*(d*2+2*n+n*d*b//8)
if __name__=='__main__':
    torch.manual_seed(1228);torch.set_num_threads(2)
    for side in range(2):
        for i,(d,h,n) in enumerate([(256,2,256),(512,1,259),(512,2,266)]):
            x=torch.randn(1,h,n,d).bfloat16()
            z=prepare(x,i,side)
            for b in range(2,7):
                a=encode(z,i,side,b);s=encode(z,i,side,b,True)
                assert len(s)==rate(d,h,n,b)
                test=decode(s,i,side,b,h,n,d,'cpu')
                assert torch.equal(test,a)and torch.isfinite(a).all()
            assert ((test-x).float().square().mean().item()<.005)
    print('30 independent physical checks passed')