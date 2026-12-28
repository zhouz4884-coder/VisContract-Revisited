"""One query bank, no external labels. Finite perturbations of the conditional image read."""
from pathlib import Path
import numpy as np,torch,json,sys,time
import engine4 as e,visual as v,bits,quant
from engine4 import Model,Read,digest,write
class Trace(Read):
    def __init__(self,p,t):
        super().__init__(p,[[]]);self.t=t;self.rows=[]
    def __call__(self,mod,q,k,val,attention_mask=None,**kw):
        z=super().__call__(mod,q,k,val,attention_mask,**kw)
        i=self.p.model.layers.get(id(mod))
        if i is None:return z
        p=self.p;owner=p.model.rule['owner'][i];T=self.t
        pk,pv=p.blocks[i];ns=pk.size(1);s=int(p.idx[0]);factor=kw['scaling']
        Q=q[0,:,-T:].reshape(ns,-1,q.size(-1)).float()*factor
        K=pk[0,:,s:].float()
        V=pv[0,:,s:].float()
        text=torch.cat((pk[:,:,:s],k),dim=2)
        lt=Q@text[0].float().transpose(1,2)
        lt[:,:,-T:]+=torch.full((T,T),-torch.inf,device='cuda').triu_(1).repeat(q.size(1)//ns,1)
        logits=Q@K.transpose(1,2)
        alpha=(logits.logsumexp(-1)-lt.logsumexp(-1)).sigmoid()
        target=logits.softmax(-1)@V
        ix=p.keep-s
        sparse=logits.index_select(-1,ix).softmax(-1)@V.index_select(1,ix)
        qq=[]
        for side,h in enumerate((pk,pv)):
            variables=quant.prepare(h[:,:,s:],owner,side)
            qq.append(torch.stack([quant.encode(variables,owner,side,b)[0].float()for b in range(2,7)]))
        K2,V2=qq
        pred=(Q@K2.transpose(-1,-2)).softmax(-1)
        out=pred[:,None]@V2[None,:]
        def error(x):return ((x-target).square().sum(-1)*alpha.square()).mean((-1,-2))
        scores=torch.cat((error(sparse).view(1),error(out).flatten()))
        self.rows.append(scores)
        return z
@torch.inference_mode()
def fit(m):
    ref=json.loads(v.origin(m.tag).read_bytes())
    cal=[]
    for j,r in enumerate(e.iterate('dev',0,12)):
        assert ref['cal'][j]['src']==r['source']
        p=m.capture(r);p.check()
        ans=Read(p,[[]]).generate()[1][0]
        hist=ans['ids'][:4]
        if ans['eos']and len(hist)<4:hist=hist+[m.ends[0]]
        x=torch.cat((p.suffix,p.suffix.new_tensor([hist[:-1]])),1);T=len(hist)
        a=Trace(p,T);scores=a.forward(x,last=T)[0]
        assert len(a.rows)==m.L
        if not j:assert torch.equal(scores,Read(p,[[]]).forward(x,last=T)[0])
        metric=torch.stack(a.rows)
        assert torch.isfinite(metric).all()and metric.min()>=0
        cal.append(dict(src=p.src,qid=r['qid'],metric=metric.tolist(),teachers=T))
        print('cal',j+1,flush=True)
    z=bits.assign(m.rule,ref,cal)
    return dict(origin=digest(v.origin(m.tag)),cal=cal,layouts=z)
def env(m):
    return dict(**m.env,argv=sys.argv,solver=digest('bits.py'),quant=digest('quant.py'),protocol=digest('precision_plan.md'),train=digest(__file__))
if __name__=='__main__':
    m=Model(sys.argv[1]);write('rates'+m.tag+'.json',dict(env=env(m),values=fit(m)))