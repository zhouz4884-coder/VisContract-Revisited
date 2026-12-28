"""A post-softmax KV-head selection control with shared-key ownership.
One fixed full-model greedy pseudo target per calibration prompt. See 强对照.md for method boundaries."""
from pathlib import Path
import os,time,math,json,sys,torch,numpy as np
import engine4 as e
sys.modules['engine']=e
import run,value_plan
from engine import Model,Read,write,ORIG,digest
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
        low=mask.clone();low[...,p.lose]=-torch.inf;low[...,p.keep]=math.log(p.n/p.m)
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
            ans=Read(p,[[]]).generate()[1][0]
            hist=run.history(ans,m)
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
                q=Read(p,[list(range(L))]).forward(x,last=len(hist))[0]
                assert torch.equal(h,q),float((h-q).abs().max())
        records.append(dict(src=r['source'],qid=r['qid'],loss=float(loss.detach()),grad=grad.cpu().tolist()))
        del cache,p,g,z,loss,grad
    arr=np.asarray([o['grad'] for o in records])
    index=np.asarray(m.rule['owner'])
    writer=np.abs(arr[:,:count]).mean(0)
    pooled=np.stack([np.abs(arr[:,index==j]).sum(1).mean(0)for j in range(count)])
    joint=np.stack([np.abs(arr[:,index==j].sum(1)).mean(0)for j in range(count)])
    cost=m.rule['price'];cap=m.rule['bill']['global']
    def individual(s):
        w=np.repeat(np.asarray(cost)//head,head).tolist()
        return value_plan.allocate(s.reshape(-1),w,cap)
    def layer(s):
        return [j*head+i for j in s for i in range(head)]
    prev=Path('Price'+('Fix' if m.tag=='B'else '')+m.tag)/'env.json'
    env=json.loads(prev.read_bytes())
    assert [c['src']for c in env['cal']]==[c['src']for c in records]
    choice=env['policy']['sets']
    result=dict(structural=layer(choice['structural']),local=layer(choice['local']),source_kl=layer(choice['joint']),
             group_abs=individual(pooled),group_joint=individual(joint),group_writer=individual(writer),
             by_layer=layer(value_plan.allocate(joint.sum(1),cost,cap)))
    # Fixed equal total weight per nonzero calibration example, no held-out labels.
    unit=arr/np.maximum(1.e-12,np.abs(arr).sum((1,2),keepdims=True))
    normalized=np.stack([np.abs(unit[:,index==i].sum(1)).mean(0)for i in range(count)])
    result['norm']=individual(normalized)
    for x in result.values():assert sum(cost[i//head]//head for i in x)==cap
    return records,result,digest(prev)
class ByHead(Read):
    def __init__(self,p,choice):
        self.choice=choice.copy();price=p.model.rule['price']
        self.names=['full']+list(choice)+['even','duplicate']
        self.choice['duplicate']=choice['structural']
        super().__init__(p,[[]for _ in self.names])
        self.gates=[];h=p.model.rule['heads']
        nall=p.model.rule['bill']['global'];size=sum(price)
        avg=p.m+(p.n-p.m)*nall//size
        assert avg*size<=nall*(p.n-p.m)+size*p.m
        for j in range(len(price)):
            mask=torch.zeros(len(self.names),h,p.n,dtype=e.DT,device='cuda')
            index=torch.tensor(np.random.default_rng(e.key_id(p.src,0)).permutation(p.n),device='cuda')
            ordered=torch.tensor(np.random.default_rng(e.key_id(p.src,j+11)).permutation(p.n),device='cuda')
            # Same m positions as in the other experiments, shared across KV heads.
            loss=torch.full((p.n,),-torch.inf,dtype=e.DT,device='cuda')
            loss[index[:p.m]]=math.log(p.n/p.m)
            for u,key in enumerate(self.names):
                if key=='even':
                    mask[u].fill_(-torch.inf);mask[u,:,ordered[:avg]]=math.log(p.n/avg)
                elif key!='full':
                    rows=torch.tensor([h*j+k not in self.choice[key]for k in range(h)],device='cuda')
                    mask[u]=torch.where(rows[:,None],loss[None,:],mask[u])
            self.gates.append(mask)
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i);p=self.p;B,H,n,_=q.shape
        pk,pv=p.blocks[i];K=torch.cat([pk.expand(B,-1,-1,-1),k],2);V=torch.cat([pv.expand(B,-1,-1,-1),v],2)
        M=torch.zeros(B,H,n,K.size(2),dtype=q.dtype,device='cuda')
        if n>1:M[:,:,:,-n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)
        feat=self.gates[p.model.rule['owner'][i]]
        M[:,:,:,p.idx]=feat.repeat_interleave(H//k.size(1),1)[:,:,None,:]
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,M,is_causal=False,**kw)
@torch.no_grad()
def trial(m,r,choice):
    p=m.capture(r);p.check();ctl=ByHead(p,choice);names=ctl.names
    z,y=ctl.generate()
    if r['ix']==0:
        z1,y1=ByHead(p,choice).generate()
        assert torch.equal(z,z1)and y==y1
    assert torch.equal(z[1],z[-1])and y[1]==y[-1]
    for a,x in choice.items():
        for b,w in choice.items():
            if x==w:assert torch.equal(z[names.index(a)],z[names.index(b)]) and y[names.index(a)]==y[names.index(b)]
    return dict(qid=r['qid'],src=r['source'],index=r['ix'],set=r['tag'],N=p.n,m=p.m,answers=dict(zip(names,y)),first=dict(zip(names,e.kl(z).tolist())),dup=True)
def main():
    name,key=sys.argv[1:3];d=Path(name);d.mkdir(exist_ok=False)
    m=Model(key);st=time.time()
    cal,choice,orig=fit(m)
    write(d/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,origin=orig,cal=cal,policies=choice,selector=digest(value_plan.__file__)))
    print('fitted',round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20)
    j=0
    for label in ('doc','chart'):
        for r in e.iterate(label,0,96):
            v=trial(m,r,choice);write(d/f'i{j:04d}.json',v)
            j+=1;print(j,label,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',j)
if __name__=='__main__':main()