"""One fit per checkpoint on a separate 12-page bank. No prompt-dependent page allocation."""
import os,sys,math,time,json,torch,numpy as np
from pathlib import Path
import engine as e,run,value_plan as vp
from engine import ORIG,Read,Model,write,info,digest,key_id
class Local(Read):
    def __init__(self,p):
        super().__init__(p,[[]]);self.mom=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        z,w=super().__call__(mod,q,k,v,attention_mask,**kw)
        i=self.p.model.layers.get(id(mod))
        if i is None:return z,w
        a,b=self.p.blocks[i]
        K=torch.cat([a,k],2)[0];V=torch.cat([b,v],2)[0]
        H=q.size(1);h=K.size(0);d=K.size(-1);g=H//h;Q=q.size(2);T=min(Q,4)
        shp=(h,g*T,d)
        dot=q[0,:,-T:].reshape(shp).float()@K.transpose(1,2).float()*kw['scaling']
        dot[:,:,-T:]+=torch.full((T,T),-torch.inf,device='cuda').triu_(1).repeat(g,1)
        probs=dot.softmax(-1)
        visual=probs.index_select(-1,self.p.idx)
        vals=V.index_select(1,self.p.idx).float()
        o=(probs@V.float()).reshape(h,g,T,d)
        p=visual.reshape(h,g,T,-1)
        hist=p[...,None]*(vals[:,None,None]-o[:,:,:,None])
        proj=mod.o_proj.weight
        u=hist.permute(2,3,0,1,4).reshape(T,self.p.n,-1).to(q.dtype)
        vectors=torch.nn.functional.linear(u,proj).float()
        read=torch.nn.functional.linear(o.reshape(H,T,d).transpose(0,1).reshape(T,-1).to(q.dtype),proj).float()
        scale=read.square().sum(-1).clamp_min(1e-12)
        N=self.p.n;m=self.p.m
        var=N/(N-1)*(N/m-1)*(vectors-vectors.mean(1,keepdim=True)).square().sum((1,2))/scale
        self.mom.append(torch.stack([p.sum(-1).mean(),var.mean()]))
        return z,w
def train(m):
    records=[]
    for i,r in enumerate(e.iterate('dev',0,12)):
        p=m.capture(r);p.check()
        first,ans=Read(p,[[]]).generate()
        hist=run.history(ans[0],m)
        risk,hit=run.probe(p,hist,{},i==0)
        ctl=Local(p);a=ctl.forward(p.suffix)[0][0,-1]
        assert torch.equal(first[0],a)
        scores=torch.stack(ctl.mom)
        assert torch.isfinite(scores).all() and len(scores)==m.L
        records.append(dict(src=r['source'],qid=r['qid'],mass=scores[:,0].tolist(),var=scores[:,1].tolist(),
                    read=[float(np.mean(risk['r'+str(j)]))for j in range(m.L)],
                    source=[float(np.mean(risk['s'+str(j)]))for j in range(len(m.rule['price']))],match=hit))
    return records
class Eval(Read):
    def __init__(self,p,rows,order):
        super().__init__(p,[[]for k in order])
        self.names=order;self.rows=rows;self.bias=[]
        base=np.random.default_rng(key_id(p.src,0)).permutation(p.n)
        for i in range(len(p.model.rule['price'])):
            independent=np.random.default_rng(key_id(p.src,i+11)).permutation(p.n)
            b=torch.zeros(len(order),p.n,dtype=e.DT,device='cuda')
            common=torch.tensor(base,device='cuda')
            ind=torch.tensor(independent,device='cuda')
            for j,name in enumerate(order):
                count=rows[name][i]
                if count==p.n:continue
                seq=ind if name=='even_ind' else common
                b[j].fill_(-torch.inf);b[j,seq[:count]]=math.log(p.n/count)
            self.bias.append(b)
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i);p=self.p;batch,H,n,D=q.shape;pk,pv=p.blocks[i]
        assert k.size(2)==self.history+n
        K=torch.cat((pk.expand(batch,-1,-1,-1),k),2);V=torch.cat((pv.expand(batch,-1,-1,-1),v),2)
        M=torch.zeros((batch,1,n,K.size(2)),dtype=q.dtype,device='cuda')
        if n>1:M[:,:,:, -n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)
        M[:,:,:,p.idx]=self.bias[p.model.rule['owner'][i]][:,None,None,:]
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,M,is_causal=False,**kw)
def test(m,r,policy):
    p=m.capture(r);p.check();lengths,bill=vp.costs(m.rule,policy,p.n,p.m)
    labels=list(lengths)
    z,y=Eval(p,lengths,labels).generate()
    assert torch.equal(z[labels.index('structural')],z[labels.index('reference')])
    assert y[labels.index('structural')]==y[labels.index('reference')]
    if r['ix']==0:
        a,b=Eval(p,lengths,labels).generate()
        assert torch.equal(a,z) and b==y
    for i,key in enumerate(labels):
        for j in range(i):
            if lengths[key]==lengths[labels[j]] and 'even_ind'not in (key,labels[j]):
                assert torch.equal(z[i],z[j]) and y[i]==y[j]
    return dict(qid=r['qid'],src=r['source'],index=r['ix'],set=r['tag'],inputs=info(p),bill=bill,answers=dict(zip(labels,y)),
        first=dict(zip(labels,e.kl(z).tolist())),dup=True)
@torch.inference_mode()
def main():
    job,tag=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    m=Model(tag);st=time.time();cal=train(m);pol=vp.select(m.rule,cal)
    print('selected',pol['sets'],round(time.time()-st,2),flush=True)
    write(d/'env.json',dict(**m.env,script=digest(__file__),cal=cal,policy=pol,algorithm=digest(vp.__file__),argv=sys.argv,
        helper=digest(run.__file__),calset=digest('../R5/doc_ring96.zip'),questions=digest('../R5/doc_ring96.json')))
    j=0
    for which in ['doc','chart']:
        for r in e.iterate(which,0,96):
            assert not any(x['src']==r['source']for x in cal)
            y=test(m,r,pol)
            write(d/f'i{j:04d}.json',y);j+=1
            print(j,which,y['inputs']['n'],round(time.time()-st,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j)
if __name__=='__main__':main()