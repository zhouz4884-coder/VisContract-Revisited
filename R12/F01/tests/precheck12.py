"""CPU-only controlled attention regression. Includes large shared offsets and a hidden suffix."""
import torch,sys,math
from types import SimpleNamespace as NS
import intervene12 as q
from guard12 import D,rd,save,hfile,utc
import torch.nn.functional as F
def orig(mod,x,k,v,mask,is_causal=False,scaling=None,**kw):
    h=x.size(1)//k.size(1)
    y=F.scaled_dot_product_attention(x,k.repeat_interleave(h,1),v.repeat_interleave(h,1),attn_mask=mask,scale=scaling,is_causal=False)
    return y.transpose(1,2).contiguous(),None
def replay(H,h,T,n,w,large):
    s=3;e=s+n;z=e+T
    x=torch.randn(1,H,T,w).bfloat16();K,V=torch.randn(2,1,h,z,w).bfloat16()
    a=K.clone();a[:,:,s:e]*=1.6
    if large:
        x[...,0]=128;K[...,0]=-400;a[...,0]=-400;V[:,:,:s,:]*=3.
    mask=torch.zeros((1,1,T,z),dtype=x.dtype)
    if T>1:mask[...,e:]=torch.full((T,T),-torch.inf,dtype=x.dtype).triu(1)
    p=NS(s=s,start=e,model=NS(rule={'full':[0],'owner':[0]}),j=0)
    packs={g:[(t,V)]for g,t in [('L',K),('G',a),('B',K)]}
    cn=NS(s=s,cut=e,per={0:torch.zeros(1,h).bfloat16()},donor={},calls=0,profile=False)
    def call(panel,donor,imp,k,omit=False):
        r=q.make(p,[0],donor,imp,panel,packs,'cpu');q.now=r
        y=q.apply(cn,orig,None,0,x,k,V,mask,dict(scaling=w**-.5),omit)[0]
        assert torch.isfinite(y).all()
        return y,q.finish(r,1)
    rates=[]
    for impl in ['res','shift','raw']:
        for d in ['LL','GL','LG','GG','BL','BG']:
            k=packs[d[1]][0][0]
            out,r=call('C2',d,impl,k,T==1)
            rates.append([r['max']['fp32_ratio'],r['max']['identity_ratio'],r['fp64'][0],r['fp64'][1]])
            if d in ['LL','GG'] and impl!='raw':assert torch.equal(out,orig(None,x,k,V,None if T==1 else mask.expand(-1,H,-1,-1).contiguous(),scaling=w**-.5)[0])
    for d in ['LL','GG','LG','GL','pL','pG','oL','oG']:
        z,ctl=call('D',d,'project',K,T==1)
        if d in ('LL','GG'):assert torch.equal(z,orig(None,x,packs[d[1]][0][0],V,None if T==1 else mask.expand(-1,H,-1,-1).contiguous(),scaling=w**-.5)[0])
    for mode in ('0','1'):
        u=call('S',mode,'switch',K)[0];v=call('S',mode,'copy',a)[0]
        assert torch.equal(u,v)
    return dict(H=H,T=T,N=n,extreme=large,metrics=torch.tensor(rates).amax(0).tolist())
if __name__=='__main__':
 torch.set_num_threads(2);torch.manual_seed(6123012)
 sample=[replay(*case)for case in [(8,1,19,252,512,False),(8,2,11,266,256,False),(28,4,1,3038,128,False),(28,4,6,2976,128,True)]]
 print(sample)
 save(D/'tests/math12.json',dict(time=utc(),results=sample,script=hfile(__file__),kernel=hfile(D/'intervene12.py')))
