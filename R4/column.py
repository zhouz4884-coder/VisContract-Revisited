"""Test a reusable support against current-layer query, periodic and uniform.
All choices made before the answer and held fixed during decode. Counts track extra K searches separately."""
from pathlib import Path
import sys,time,math,json,torch,hashlib
import torch.nn.functional as F
import pilot
from pilot import t,pr,write,sha,DT
arms=['all','same','local','period','stride','impact','spread','smoothfree','localraw','copy']
def evidence(q,key,value,w,v,sc):
    H,L,D=q.shape;G,N,_=key.shape;g=H//G
    a=torch.cat([key,w],1).float()
    logits=(q.float().reshape(G,g,L,D)@a[:,None].transpose(-1,-2))*sc
    logits[...,-L:]+=torch.full((L,L),-torch.inf,device='cuda').triu_(1)
    prob=logits.softmax(-1)
    readout=prob@torch.cat([value,v],1).float()[:,None]
    x=value.float();vnorm=x.square().sum(-1)
    ds=(vnorm[:,None,None,:]+readout.square().sum(-1,keepdim=True)-2*(readout@x[:,None].transpose(-1,-2))).clamp_min(0)
    local=prob[...,:N]
    # True single-row removal norm under fixed logits per query and head,
    # aggregated RMS across heads/tokens, no later-layer information.
    cost=local/(1-local).clamp_min(1e-7)
    geo=(cost.square()*ds).mean((0,1,2)).sqrt()
    raw=local.mean((0,1,2))
    def smooth(z):return F.avg_pool1d(z[None,None],5,1,2,count_include_pad=False).flatten()
    return smooth(geo),raw
class Probe:
    def __init__(self,p):
        self.p=p;self.pre=True;self.ids={};self.rank=None;self.base=None;self.issued={};self.info=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        p=self.p;i=mod.layer_idx;L=q.shape[-2];n=p.counts[i]
        A,B=p.fetch(i)
        K=torch.cat((A[None].expand(len(arms),-1,-1,-1),p.pt[i,0][None].expand(len(arms),-1,-1,-1),k),2)
        V=torch.cat((B[None].expand(len(arms),-1,-1,-1),p.pt[i,1][None].expand(len(arms),-1,-1,-1),v),2)
        mask=t.mk_mask(len(arms),L,K.size(2),[])
        if i<12:mask[...,:n]=math.log(p.n/n)
        if self.pre and i>=14:
            def score(j):return t.score(q[j],A,K[j,:,n:],kw['scaling'])
            if i==14:
                assert torch.equal(q,q[:1].expand_as(q));a=score(0)
                cost,raw=evidence(q[0],A,B,K[0,:,n:],V[0,:,n:],kw['scaling'])
                self.base=t.choose(a,p.B);self.cur=self.base;self.rank=torch.argsort(a,descending=True,stable=True)
                self.impact=t.choose(cost,p.B)
                self.plain=t.choose(raw,p.B)
                self.fixed=(torch.arange(p.B,device='cuda')*4).clamp_max(p.n-1)
            else:
                local=t.choose(score(2),p.B)
                qq=q[8].float().reshape(A.shape[0],-1,L,A.shape[-1]);ls=(qq@K[8].float()[:,None].transpose(-1,-2))*kw['scaling']
                ls[...,-L:]+=torch.full((L,L),-torch.inf,device='cuda').triu_(1)
                localraw=t.choose(ls.softmax(-1)[...,:n].mean((0,1,2)),p.B)
                if i in (19,23):self.cur=t.choose(score(3),p.B)
                # Rotate part of the omitted boundary periodically without observing any new scores.
                # This is an intentionally weak, same-information turnover control.
                width=p.B//4
                offset=((i-15)%4)*width
                spill=torch.cat([self.rank[:p.B-width],self.rank[p.B+offset:p.B+offset+width]]).sort().values
                self.ids[i]=[None,self.base,local,self.cur,self.fixed,self.impact,spill,self.plain,localraw,self.base]
                hits=torch.zeros(p.n,dtype=torch.bool,device='cuda');hits[local]=True
                self.info.append(torch.stack([hits[self.base].float().mean(),hits[self.impact].float().mean()]))
        if i>=15:
            for j,idx in enumerate(self.ids[i]):
                if idx is None:continue
                mask[j,:,:,:n]=-torch.inf;mask[j,:,:,idx]=0
        return t.ORIG(mod,q,K,V,mask,**kw)
@torch.inference_mode()
def main():
    job,folder,qf,style=sys.argv[1:];d=Path(job);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),script=sha(__file__),engine=sha(t.__file__),argv=sys.argv,arms=arms))
    tk,net=t.init();rows=t.questions(qf);st=time.time();print('loaded')
    for j,u in enumerate(rows):
        f=Path(folder)/f"{u['index']:03d}_twelve.lkv"
        p=pr.File(f);rr=[]
        for a in u['qs']:
            ctl=Probe(p);pred,lg=t.forward(net,tk,p,t.suffix(tk,a['q'],style),arms,ctl)
            assert torch.equal(lg[1],lg[-1]) and pred['same']==pred['copy']
            count=sum(p.counts[:15])+13*p.B
            rr.append(dict(key=a['id'],reads={k:sum(p.counts) if k=='all' else count for k in arms},
                        output=pred,overlap=torch.stack(ctl.info).tolist(),first_kl=(lg[0].softmax(0)*(lg[0].log_softmax(0)-lg.log_softmax(1))).sum(1).clamp_min(0).tolist()))
        write(d/f'i{j:04d}.json',dict(id=u['id'],N=p.n,S=p.S,rows=rr,sha=sha(f),bytes=p.length))
        print(j+1,round(time.time()-st,1))
    print('completed',len(rows))
if __name__=='__main__':main()
