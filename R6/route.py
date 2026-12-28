"""One-layer partition interventions on short native suffixes. Keep K/V unchanged, edit score offsets."""
import sys,os,time,json,math
from pathlib import Path
import torch
import engine2 as e
sys.modules['engine']=e
import run
from engine import Read,Model,write,ORIG,digest
class Routing(Read):
    def __init__(self,p,indices):
        self.ids=indices
        self.effects=[]
        arms=[[]]
        for i in indices:arms.extend([[i],[],[i]])
        arms.append([])
        super().__init__(p,arms)
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        base,w=super().__call__(mod,q,k,v,attention_mask,**kw)
        if i not in self.ids:return base,w
        p=self.p
        assert self.history==0
        ix=self.ids.index(i)*3+1;ip=ix+1;iw=ix+2
        h=q.size(1);n=q.size(2);g=h//k.size(1)
        K,V=p.blocks[i]
        common=torch.cat([K,k[:1]],2)
        Q=q[0].float().reshape(k.size(1),g*n,-1)
        scores=(Q@common[0].float().transpose(-1,-2)).reshape(h,n,-1)*kw['scaling']
        full,thin=self.m
        raw=scores+full[0].float()
        z=raw.index_select(-1,p.idx)
        y=raw.index_select(-1,p.keep)
        L=z.logsumexp(-1,keepdim=True)
        beta=thin[0].index_select(-1,p.keep[:1]).float()
        S=(y+beta).logsumexp(-1,keepdim=True);delta=S-L
        text=raw.clone();text[...,p.idx]=-torch.inf
        lt=text.logsumexp(-1,keepdim=True)
        alpha=(L-lt).sigmoid();red=(S-lt).sigmoid()
        current=torch.cat([full,thin],0).expand(2,h,-1,-1).contiguous()
        def call(mask):
            U=torch.cat([K.expand(2,-1,-1,-1),k[ip:iw+1]],2)
            W=torch.cat([V.expand(2,-1,-1,-1),v[ip:iw+1]],2)
            kk=dict(kw);kk.pop('is_causal',None)
            return ORIG(mod,q[ip:iw+1],U,W,mask,is_causal=False,**kk)[0]
        pre=(q[ix:iw+1]-q[:1]).abs().amax()
        self_gap=(call(current)-base[ip:iw+1]).abs().amax()
        current[0,:,:,p.idx]=delta.to(q.dtype)
        current[1,:,:,p.keep]=(beta-delta).to(q.dtype)
        a=(z+current[0].index_select(-1,p.idx[:1]).float()).logsumexp(-1,keepdim=True)
        b=(y+current[1].index_select(-1,p.keep[:1]).float()).logsumexp(-1,keepdim=True)
        after=call(current)
        control=torch.stack([pre.float(),self_gap.float(),alpha.mean(),red.mean(),(alpha-red).abs().mean(),
                             ((a-lt).sigmoid()-red).abs().mean(),((b-lt).sigmoid()-alpha).abs().mean()])
        self.effects.append(control)
        out=base.clone();out[ip:iw+1]=after
        return out,w
def runone(m,r):
    p=m.capture(r);p.check();hist=run.history(Read(p,[[]]).generate()[1][0],m)
    seq=torch.cat([p.suffix,p.suffix.new_tensor([hist[:-1]])],1)
    centers=m.rule['groups']['center']
    selected=sorted(set([i+t for i in centers for t in (-2,0,2)]))
    results={};step=5
    for j in range(0,len(selected),step):
        here=selected[j:j+step];padded=here+[-(q+1)for q in range(step-len(here))]
        ctl=Routing(p,padded)
        z=ctl.forward(seq,last=len(hist))[0]
        if r['ix']==0:assert torch.equal(z,Routing(p,padded).forward(seq,last=len(hist))[0])
        assert torch.equal(z[0],z[-1])
        if j==0:ref=z[0].clone()
        else:assert torch.equal(ref,z[0])
        vals=torch.stack(ctl.effects)
        assert vals[:,:2].max()==0 and torch.isfinite(vals).all(),vals.tolist()
        kl=e.kl(z)[1:-1].reshape(step,3,-1)
        for idx,t,u in zip(here,vals.tolist(),kl.tolist()):
            results[idx]=dict(check=t,drop=u[0],mass=u[1],within=u[2])
    return dict(qid=r['qid'],src=r['source'],set=r['tag'],ix=r['ix'],layers=results)
@torch.inference_mode()
def main():
    job,tag=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    m=Model(tag);st=time.time()
    write(d/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,shared_helper=digest(run.__file__)))
    j=0
    for task in ('doc','chart'):
        for r in e.iterate(task,0,24):
            y=runone(m,r);write(d/f'i{j:04d}.json',y)
            j+=1;print(j,task,round(time.time()-st,1),flush=True)
    print('completed',j)
if __name__=='__main__':main()