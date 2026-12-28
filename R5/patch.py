"""Fixed common token path. Intervention on visual increment, conditional location weights or modality mass.
Only the selected pair is patched. No answer tokens are exchanged between branches."""
from pathlib import Path
import json,time,math,sys,os,torch
import scan as s,adapters as ad,evaluate
from adapters import t,sha,write
names=['bf','00','10','01','11','d10','d11','pi10','pi11','mass10','mass11','self10','self11','full2']
class Intervention(s.Ctrl):
    def __init__(self,net,u,pair):
        i,j=sorted(pair);self.i=i;self.j=j
        A,B=1<<i,1<<j
        # A is always earlier than B. 1 means thin.
        ids=[0,0,A,B,A|B,A,A|B,A,A|B,A,A|B,A,A|B,0]
        super().__init__(net,u,list(zip(names,ids)))
        self.log=[];self.res=None;self.rms=None;self.last=None
    def hook(self,module,args):
        h=args[0].float()
        eps=getattr(module,'variance_epsilon',getattr(module,'eps',1.e-6))
        if eps is None:eps=1.e-6
        self.rms=torch.sqrt(h.square().mean(-1)+eps)
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        z,w,K,V,M=self.core(mod,q,k,v,kw)
        if mod.layer_idx//self.net.group!=self.j:return z,w
        u=self.u
        s0,e=u['s'],u['e']
        mm=M.clone();mm[...,s0:e]=-torch.inf
        excl=t.ORIG(mod,q,K,V,mm,**kw)[0].float()
        d=z.float()-excl
        h,n,g=K.shape[1],q.shape[-2],q.shape[1]//K.shape[1]
        def visible(idx):
            # Recompute conditional visual data for the few involved paths in FP32.
            qs=q[idx].float().reshape(h,g,n,-1)
            lg=(qs@K[idx].float()[:,None].transpose(-1,-2))*kw['scaling']+M[idx].float()
            alpha=lg.softmax(-1)[...,s0:e].sum(-1,keepdim=True)
            cond=lg[...,s0:e].softmax(-1)
            mu=cond@V[idx,:,s0:e].float()[:,None]
            def flatten(y):return y.reshape(h*g,n,-1).transpose(0,1)
            return flatten(alpha),flatten(mu),cond
        zz=z.clone()
        for target,donor in [(5,1),(6,3),(11,2),(12,4)]:
            zz[target]=(excl[target]+d[donor]).to(z.dtype)
        for j,donor in enumerate((1,3)):
            aa,mu,dist=visible(donor)
            for dst in (7+j,9+j):
                ai,mi,ds=visible(dst)
                if dst<9:
                    dz=ai*(mu-mi)
                    tv=(dist-ds).abs().sum(-1).mean()/2
                    self.log.append(torch.stack([tv,(aa-ai).abs().mean(),dz.norm(),d[donor].norm()]))
                else:
                    dz=(aa-ai)*(mi-excl[dst])
                zz[dst]=(z[dst].float()+dz).to(z.dtype)
        return zz,w
def one(net,proc,r,pair,check):
    u=s.pre(net,proc,r,4,check)
    ctl=Intervention(net,u,pair)
    lm=net.model.language_model
    hk=lm.norm.register_forward_pre_hook(ctl.hook)
    length=len(u['ctl']['teacher'])
    try:
        z=ad.forward(net,u['pos'],u['inputs'],ctl,len(names),length)
    finally:hk.remove()
    assert torch.equal(z[1],z[-1]) and torch.equal(z[11],z[2]) and torch.equal(z[12],z[4])
    if check:
        ctl2=Intervention(net,u,pair)
        assert torch.equal(z,ad.forward(net,u['pos'],u['inputs'],ctl2,len(names),length))
    metrics=s.evaluate(z,[(n,0) for n in names])
    hi={i:z[i+1] for i in range(4)}
    contrast=evaluate.details([dict(pair=pair,tags=['chosen'],hi=[0,1,2,3],lo=[0,1,2,3],swaps=[0,1,2,3,0,1])],hi,z[0])[0][0]['hi']
    return dict(qid=r['qid'],src=r['src'],ctl=u['ctl'],n=u['n'],m=u['m'],metrics=metrics,decomp=contrast,controls=True,
        rms=dict(zip(names,ctl.rms[:,-length:].tolist())),log=torch.stack(ctl.log).tolist(),teacher_match=metrics['bf']['top']==u['ctl']['teacher'])
@torch.inference_mode()
def main():
    job,name,folder=sys.argv[1:4];d=Path(job);d.mkdir(exist_ok=False)
    cfg=Path(folder)/'choice.json';rule=json.loads(cfg.read_text());pair=rule['pairs']['proposed']
    start=time.time();net,proc=ad.load(name)
    assert net.G==rule['n']
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),rules=rule,choice=sha(cfg),
        scanner=sha(s.__file__),norm=type(net.model.language_model.norm).__name__,head_bias=getattr(net.lm_head,'bias',None) is not None))
    j=0
    for tag,stop in [('doc',27),('text',24)]:
        for r in ad.iterate(tag,0,stop):
            z=one(net,proc,r,pair,r['idx']==0);z['set']=tag
            write(d/f'i{j:04d}.json',z);j+=1
            print(j,tag,round(time.time()-start,2),z['teacher_match'],int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j)
if __name__=='__main__':main()
