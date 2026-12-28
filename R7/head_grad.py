"""One-round gate adaptation from R6/gates_ext.py for four unweighted prefix anchors."""
import torch,math
import engine4 as e
from engine4 import Read,ORIG
def anchor(n):return [((2*i+1)*n)//8 for i in range(4)]
class Grad(Read):
    def __init__(self,p,g):
        super().__init__(p,[[]]);self.g=g
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i);p=self.p;_,H,n,_=q.shape
        pk,pv=p.blocks[i]
        K=torch.cat([pk,k],2);V=torch.cat([pv,v],2)
        mask=torch.zeros(1,1,n,K.size(2),device='cuda',dtype=q.dtype)
        if n>1:mask[0,0,:,-n:]=torch.full((n,n),-torch.inf,device='cuda',dtype=q.dtype).triu_(1)
        low=mask.clone();low[...,p.lose]=-torch.inf
        kw.pop('is_causal',None)
        a=ORIG(mod,q,K,V,mask,is_causal=False,**kw)[0];b=ORIG(mod,q,K,V,low,is_causal=False,**kw)[0]
        assert a.size(2)==H and H%k.size(1)==0
        # At g=1 the high path stays exactly intact; at g=0 the low path is selected.
        g=self.g[i].repeat_interleave(H//k.size(1)).view(1,1,H,1)
        return (a.float()+(1.-g)*(b.float()-a.float())).to(a.dtype),None
def fit(m):
    head=m.rule['heads'];L=m.L;count=len(m.rule['price'])
    records=[]
    for r in e.iterate('dev',0,12):
        with torch.no_grad():
            p=m.capture(r);p.check()
            p.keep=p.idx[torch.tensor(anchor(p.n),device='cuda')]
            p.lose=p.idx[~torch.isin(p.idx,p.keep)]
            ans=Read(p,[[]]).generate()[1][0]
            hist=ans['ids'][:4]
            if ans['eos'] and len(hist)<4:hist=hist+[m.ends[0]]
            assert 1<=len(hist)<=4
            x=torch.cat([p.suffix,p.suffix.new_tensor([hist[:-1]])],1)
            base=Read(p,[[]]).forward(x,last=len(hist))[0]
            goal=base.argmax(-1).flatten()
        g=torch.ones((L,head),device='cuda',dtype=torch.float32,requires_grad=True)
        z,cache=Grad(p,g).forward(x,last=len(hist))
        assert torch.equal(z,base),float(abs(z-base).max())
        loss=torch.nn.functional.cross_entropy(z[0],goal)
        grad=torch.autograd.grad(loss,g)[0]
        assert torch.isfinite(grad).all()and grad.abs().sum()>0
        if not r['ix']:
            with torch.no_grad():
                h=Grad(p,torch.zeros_like(g)).forward(x,last=len(hist))[0]
                q=Read(p,[list(range(L))],comp=False).forward(x,last=len(hist))[0]
                assert torch.equal(h,q),float((h-q).abs().max())
        records.append(dict(src=r['source'],qid=r['qid'],loss=float(loss.detach()),n=p.n,anchors=anchor(p.n),grad=grad.cpu().tolist()))
        del cache,p,g,z,loss,grad
    return records
