"""Isolate modality mass and conditional location by log-partition interventions in exactly one full-precision layer."""
from pathlib import Path
import sys,os,time,json,math,torch
import phase,robust,scan,adapters3 as ad
from adapters3 import t,write,sha
class Partition(scan.Ctrl):
    def __init__(self,net,u,ids):
        self.ids=ids;self.test=[]
        plan=[('bf',0)]+[(str(i)+s,m) for i in ids for s,m in [('drop',1<<i),('mass',0),('within',1<<i)]]+[('dup',0)]
        super().__init__(net,u,plan)
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        z,w,K,V,M=self.core(mod,q,k,v,kw);i=mod.layer_idx
        if i not in self.ids:return z,w
        a0=self.ids.index(i)*3+1;aa=a0+1;pp=a0+2
        s=self.u['s'];e=self.u['e'];m=self.u['m'];n=q.size(2);H=q.size(1);h=K.size(1);g=H//h
        # Before the first and only intervention each branch still has identical native text states.
        err=(q[a0:pp+1]-q[:1]).abs().amax()
        def raw(idx,num):
            scores=q[idx].float().reshape(h,g*n,-1)@K[idx,:,s:s+num].float().transpose(-1,-2)
            return scores.reshape(H,n,num)*kw['scaling']
        big=raw(0,e-s);small=raw(a0,m)
        beta=M[a0,0,:,s:s+1].float()
        A=big.logsumexp(-1,keepdim=True);B=(small+beta).logsumexp(-1,keepdim=True)
        diff=B-A
        masks=M[aa:pp+1].float().expand(-1,H,-1,-1).contiguous()
        masks[0,:,:,s:e]=diff
        masks[1,:,:,s:s+m]=beta-diff
        check1=((big+diff).logsumexp(-1,keepdim=True)-B).abs().amax()
        check2=((small+beta-diff).logsumexp(-1,keepdim=True)-A).abs().amax()
        rest=torch.cat([K[0,:,:s],K[0,:,e:]],1)
        ztext=(q[0].float().reshape(h,g*n,-1)@rest.float().transpose(-1,-2)).reshape(H,n,-1)*kw['scaling']
        ztext+=torch.cat([M[0,0,:,:s],M[0,0,:,e:]],-1)[None]
        T=ztext.logsumexp(-1,keepdim=True)
        harm=(A-T).sigmoid();new=(B-T).sigmoid()
        masks=masks.to(q.dtype)
        va=(big+masks[0,:,:,s:s+1].float()).logsumexp(-1,keepdim=True)
        vb=(small+masks[1,:,:,s:s+1].float()).logsumexp(-1,keepdim=True)
        e1=((va-T).sigmoid()-new).abs();e2=((vb-T).sigmoid()-harm).abs()
        ident=M[aa:pp+1].expand(-1,H,-1,-1).contiguous()
        unchanged=t.ORIG(mod,q[aa:pp+1],K[aa:pp+1],V[aa:pp+1],ident,**kw)[0]
        exact=(unchanged-z[aa:pp+1]).abs().amax().float()
        self.test.append(torch.stack([err.float(),check1,check2,harm.mean(),new.mean(),(new-harm).abs().mean(),diff.abs().mean(),exact,e1.mean(),e2.mean(),e1.amax(),e2.amax()]))
        z=z.clone()
        z[aa:pp+1]=t.ORIG(mod,q[aa:pp+1],K[aa:pp+1],V[aa:pp+1],masks,**kw)[0]
        return z,w
def intervention(net,u,ids,check):
    ctl=Partition(net,u,ids)
    z=ad.forward(net,u['pos'],u['inputs'],ctl,len(ctl.names),len(u['ctl']['teacher']))
    assert torch.equal(z[0],z[-1])
    if check:assert torch.equal(z,ad.forward(net,u['pos'],u['inputs'],Partition(net,u,ids),len(ctl.names),len(u['ctl']['teacher'])))
    t=torch.stack(ctl.test);assert len(t)==len(ids) and t[:,0].max()==0 and t[:,1:3].max()<1e-4 and t[:,7].max()==0,t.tolist()
    lp=z.log_softmax(-1)
    kl=(lp[0].exp()*(lp[0]-lp)).sum(-1).clamp_min(0)
    assert torch.isfinite(kl).all()
    return {i:dict(check=test,drop=d[0],mass=d[1],within=d[2])for i,test,d in zip(ids,t.tolist(),kl[1:-1].reshape(len(ids),3,-1).tolist())}
@torch.inference_mode()
def main():
    name=sys.argv[1];d=Path(name);d.mkdir(exist_ok=False)
    if 'PHASE_MEM' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['PHASE_MEM']),0)
    net,proc=ad.load('gemma');pairs=phase.inspect(net)
    net.group=1;net.G=net.L
    ad.sets['phase']=('doc_phase96.zip','doc_phase96.json','doc')
    groups=[pairs['center'],[7,13,19,21,27]]
    write(d/'env.json',dict(**ad.identity(net),script=sha(__file__),argv=sys.argv,groups=groups,scanner=sha(scan.__file__),
        phase=sha(phase.__file__),archive=sha('doc_phase96.zip')))
    start=time.time()
    for j,r in enumerate(ad.iterate('phase',0,96)):
        base=scan.pre(net,proc,r,4,False);u=robust.make(base,'bf16')
        data={}
        for ids in groups:data.update(intervention(net,u,ids,j==0))
        write(d/f'i{j:04d}.json',dict(src=r['src'],qid=r['qid'],layers=data,T=len(u['ctl']['teacher'])))
        print(j+1,round(time.time()-start,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert j==95;print('completed',j+1)
if __name__=='__main__':main()