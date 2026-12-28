"""Does a page need finer information late during prefill and earlier during decode?
Same rank, same file, same row count each phase, no prior-answer selection."""
import sys,time,hashlib,math
from pathlib import Path
import pilot
from pilot import torch,t,pr,write,sha,DT
bands={'A':tuple(range(20,24)),'B':tuple(range(24,28)),'E':(20,22,24,26),'M':tuple(range(19,23)),'F':tuple(range(15,19))}
arms=['all','quarter','uniform','AA','AB','BA','BB','EE','MM','FF','BAfix','repeat']
def take(kind,i,n,pre):
    b=math.ceil(n/4)
    if i<15:return n
    if kind in ('all','repeat'):return n
    if kind=='uniform':
        base,left=divmod(4*n+9*b,13)
        return base+int(i<15+left)
    if kind=='quarter':return b
    return n if i in bands[kind[int(not pre)]] else b
class Probe:
    def __init__(self,p):
        self.p=p;self.pre=True;self.pattern={};self.read={};self.masks={}
    def plan(self,s):
        p=self.p;N=p.n
        rank=torch.argsort(s,descending=True,stable=True)
        self.rhash=hashlib.sha256(rank.cpu().numpy().tobytes()).hexdigest()
        pos=torch.arange(N,device='cuda')
        stride=(pos[:p.B]*4).clamp_max(N-1)
        for phase in [True,False]:
            self.read[phase]=dict()
            for kind in arms:
                self.read[phase][kind]=p.counts[:15]+[take(kind,i,N,phase) for i in range(15,28)]
                if kind not in ('all','repeat','quarter'):
                    assert sum(self.read[phase][kind][15:])==4*N+9*p.B
            for i in range(15,28):
                allowed=[]
                for name in arms:
                    m=self.read[phase][name][i]
                    ids=pos if m==N else stride if name=='BAfix' else rank[:m]
                    cond=torch.zeros(N,dtype=torch.bool,device='cuda')
                    cond[ids]=True;allowed.append(cond)
                self.pattern[phase,i]=torch.stack(allowed)[:,None,None,:]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        p=self.p;i=mod.layer_idx;L=q.shape[-2];n=p.counts[i]
        A,B=p.fetch(i)
        K=torch.cat([A[None].expand(len(arms),-1,-1,-1),p.pt[i,0][None].expand(len(arms),-1,-1,-1),k],2)
        V=torch.cat([B[None].expand(len(arms),-1,-1,-1),p.pt[i,1][None].expand(len(arms),-1,-1,-1),v],2)
        if i==14 and self.pre:
            assert torch.equal(q,q[:1].expand_as(q));self.plan(t.score(q[0],A,K[0,:,n:],kw['scaling']))
        if i<15:
            mask=t.mk_mask(1,L,K.shape[2],[])
            if i<12:mask[...,:n]=math.log(p.n/n)
        else:
            mask=t.mk_mask(len(arms),L,K.shape[2],[])
            mask[...,:n].masked_fill_(~self.pattern[self.pre,i],-torch.inf)
        return t.ORIG(mod,q,K,V,mask,**kw)
@torch.inference_mode()
def main():
    job,source,qs,style=sys.argv[1:];d=Path(job);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),script=sha(__file__),engine=sha(t.__file__),argv=sys.argv,bands=bands))
    tk,net=t.init();st=time.time();rows=t.questions(qs);j=0
    for x in rows:
        f=Path(source)/f"{x['index']:03d}_twelve.lkv";p=pr.File(f);rr=[]
        for r in x['qs']:
            ctl=Probe(p);ans,l=t.forward(net,tk,p,t.suffix(tk,r['q'],style),arms,ctl)
            assert torch.equal(l[0],l[-1]) and ans['all']==ans['repeat']
            for a,b in [('AA','AB'),('BA','BB')]:assert torch.equal(l[arms.index(a)],l[arms.index(b)])
            rr.append(dict(key=r['id'],output=ans,reads={k:sum(v) for k,v in ctl.read[True].items()},rank=ctl.rhash))
        write(d/f'i{j:04d}.json',dict(id=x['id'],N=p.n,S=p.S,bytes=p.length,rows=rr,sha=sha(f)))
        j+=1;print(j,round(time.time()-st,1))
    print('completed',j)
if __name__=='__main__':main()
