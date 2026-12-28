"""Same model, fixed prefix, causal suffix. Two tariff families, never compared for budget."""
from pathlib import Path
import math,json,sys,time,numpy as np,torch
import engine4 as e, visual as v, bridge_plan as bp, position_plan as pp,head_grad
from engine4 import Model,Read,ORIG,digest,key_id,write
class Control(Read):
    def __init__(self,p,plan,layout,ranks):
        policy=bp.specs();self.names=['full']+list(policy)+list(plan)+['repeat']
        super().__init__(p,[[]for _ in self.names]);H=p.model.rule['heads'];self.bias=[]
        coverage={a:np.zeros(p.n,dtype=int)for a in policy}
        for i in range(len(p.model.rule['price'])):
            b=np.full((len(self.names),H,p.n),-np.inf,np.float32)
            b[0]=0.
            for j,(label,(kind,alts)) in enumerate(policy.items(),start=1):
                ix=bp.indices(p.src,p.n,kind,i,layout[alts],ranks,key_id)
                b[j][:,ix]=0.
                assert np.isfinite(b[j]).sum()==H*layout[alts][i]
                coverage[label][ix]+=p.model.rule['price'][i]
            for j,(label,selected)in enumerate(plan.items(),start=1+len(policy)):
                b[j][:,bp.anchor(p.n)]=0.
                for a in range(H):
                    if i*H+a in selected:b[j,a]=0.
            b[-1]=b[self.names.index('div_last')]
            self.bias.append(torch.tensor(b,device='cuda',dtype=e.DT))
        for k in ['div','exact']:assert np.array_equal(coverage[k+'_last'],coverage[k+'_prev'])
        assert min(coverage['cycle_flat'])>0
        self.cov={k:int(np.count_nonzero(z))for k,z in coverage.items()}
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i);p=self.p;B,H,n,D=q.shape;a,b=p.blocks[i]
        K=torch.cat((a.expand(B,-1,-1,-1),k),2);V=torch.cat((b.expand(B,-1,-1,-1),v),2)
        M=torch.zeros(B,H,n,K.size(2),device='cuda',dtype=q.dtype)
        if n>1:M[:,:,:,-n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)
        bias=self.bias[p.model.rule['owner'][i]]
        M[:,:,:,p.idx]=bias.repeat_interleave(H//k.size(1),1)[:,:,None,:]
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,M,is_causal=False,**kw)
@torch.inference_mode()
def one(m,r,plan,meas):
    p,x,blank=v.capture(m,r['image'],r['source'],r['style'])
    H=pp.unitgram(x.cpu().numpy());order=np.random.default_rng(key_id(p.src,271)).permutation(p.n)
    ranks=dict(div=pp.maxmin(H),exact=order[pp.logdet(H[np.ix_(order,order)],block=1,pool=p.n)].tolist())
    z,cost=bp.layouts(m.rule,meas,p.n)
    ctl=Control(p,plan,z,ranks);q=v.bind(m,p,blank,r);a,b=ctl.generate()
    ids=ctl.names;j=ids.index('div_last')
    assert torch.equal(a[j],a[-1])and b[j]==b[-1]
    for s,x in plan.items():
        for t,y in plan.items():
            if x==y:assert torch.equal(a[ids.index(s)],a[ids.index(t)])and b[ids.index(s)]==b[ids.index(t)]
    if r['ix']==0:
        aa,bb=ctl.generate();assert torch.equal(aa,a)and bb==b
    return dict(index=r['ix'],src=p.src,qid=r['qid'],inputs=e.info(p),layouts=z,bill=cost,ranks=ranks,coverage=ctl.cov,
       answers=dict(zip(ids,b)),duplicate=True,native=m.native(q)if not r['ix']%12 else None)
def main(job,key):
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key)
    ref=json.loads(v.origin(key).read_bytes())
    st=time.time();cal=head_grad.fit(m)
    assert [a['src']for a in cal]==[a['src']for a in ref['cal']]
    plan,cap=bp.gates(m.rule,cal)
    write(d/'env.json',dict(**v.environment(m),bridge=digest(__file__),gates=digest(head_grad.__file__),bp=digest(bp.__file__),
        alloc=digest('value_plan.py'),protocol_extra=digest('补充对照.md'),scores=cal,chosen=plan,cap=cap))
    print('fit',round(time.time()-st,1))
    e.SETS['new']=('doc_new96','doc')
    for i,r in enumerate(e.iterate('new',0,96)):
        x=one(m,r,plan,ref['policy']['measures'])
        write(d/f'i{i:04d}.json',x)
        print(i+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',96)
if __name__=='__main__':main(*sys.argv[1:])