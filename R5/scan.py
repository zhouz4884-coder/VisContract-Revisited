"""Two endpoint probes per block. Calibration only observes continuous losses under a common teacher history.
No task labels or two-block scores are needed for the proposed screen."""
import os,hashlib,sys,torch,math,json,time,itertools
from pathlib import Path
import adapters as ad
from adapters import b,t,DT,a,write,sha
import cube
def pre(net,proc,r,maxsteps=4,repeat=False,anchor='B16'):
    cache,s,e,pos,ts,native,f=ad.make(net,proc,r)
    n=e-s;m=math.ceil(n/16)
    inputs=ts
    ys=[]
    for j in range(maxsteps):
        scores=ad.forward(net,pos,inputs,ad.Control(net,cache,ts.size(1)))[0,-1]
        if j==0:
            diff=(scores-native).abs().max().item()
            kl=float((native.softmax(-1)*(native.log_softmax(-1)-scores.log_softmax(-1))).sum())
            same=bool(scores.argmax()==native.argmax())
            if repeat:
                assert torch.equal(scores,ad.forward(net,pos,inputs,ad.Control(net,cache,ts.size(1)))[0,-1])
        u=int(scores.argmax(-1));ys.append(u)
        if u in net.stop_r5 or j==maxsteps-1:break
        inputs=torch.cat([inputs,ts.new_tensor([[u]])],1)
    if anchor=='B16':
        features,ok,_=a.feats(cache,s,e,torch.float32)
        ord=a.block(features,ok,[m]).sort().values
        del features,ok
    else:ord=((torch.arange(m,device='cuda')+.5)*n/m).long()
    blocks=cube.compressed(cache,s,e,ord)
    ctl=dict(teacher=ys,native_replay_same=same,absmax=diff,kl_native=kl)
    return dict(cache=cache,s=s,e=e,pos=pos,ts=ts,n=n,m=m,inputs=inputs,ord=ord,blocks=blocks,ctl=ctl)
def spec(net):
    G=net.G;end=(1<<G)-1
    return [('bf',0),('full',0),('low',end)]+[('single'+str(i),1<<i) for i in range(G)]+[('rescue'+str(i),end^(1<<i)) for i in range(G)]+[('K2',0),('V2',0),('full2',0)]
class Ctrl:
    def __init__(self,net,u,plan):
        self.net=net;self.u=u;self.names=[v for v,_ in plan]
        self.bits=torch.tensor([q for _,q in plan],device='cuda')
        self.G=net.G;self.nq=u['ts'].size(1);self.masks={};self.pre=True
    def state(self,l,group,side,text):
        u=self.u;s,e=u['s'],u['e']
        raw=u['cache'][l][side];hi,lo=u['blocks'][l][side]
        batch=text.size(0)
        islow=self.flag[group]
        x=torch.where(islow,lo[None],hi[None])
        for name in ('bf','V2' if side==0 else 'K2'):
            if name in self.names:x[self.names.index(name)]=raw[0,:,s:e]
        return torch.cat((raw[:,:,:s].expand(batch,-1,-1,-1),x,raw[:,:,e:].expand(batch,-1,-1,-1),text),2)
    def core(self,mod,q,k,v,kw):
        u=self.u;i=mod.layer_idx;g=i//self.net.group
        if i==0:self.masks={};self.flag=[((self.bits>>h)&1).bool().reshape(-1,1,1,1) for h in range(self.G)]
        K=self.state(i,g,0,k);V=self.state(i,g,1,v)
        if g not in self.masks:
            f=ad.mask(self.net,q.shape[0],q.shape[2],K.size(-2),self.nq if self.pre else 0)
            f[:,:,:,u['s']:u['s']+u['m']]=self.flag[g]*math.log(u['n']/u['m'])
            f[:,:,:,u['s']+u['m']:u['e']].masked_fill_(self.flag[g],-torch.inf)
            self.masks[g]=f
        m=self.masks[g]
        z,w=t.ORIG(mod,q,K,V,m,**kw)
        return z,w,K,V,m
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        z,w,*_=self.core(mod,q,k,v,kw)
        return z,w
def evaluate(z,plan):
    scores=z.float();lp=scores.log_softmax(-1)
    assert torch.isfinite(lp).all()
    high=lp[1];teacher=lp[0]
    kl=(teacher.exp()*(teacher-lp)).sum(-1).clamp_min(0)
    kh=(high.exp()*(high-lp)).sum(-1).clamp_min(0)
    top=teacher.topk(2,dim=-1).indices
    margin=scores.gather(-1,top[None].expand(scores.shape[0],-1,-1))
    return {tag:dict(kl=l,high=h,margin=m,top=a) for (tag,_),l,h,m,a in zip(plan,kl.tolist(),kh.tolist(),(margin[:,:,0]-margin[:,:,1]).tolist(),scores.argmax(-1).tolist())}
def run(net,proc,r,check=False):
    u=pre(net,proc,r,4,check)
    plan=spec(net);ctl=Ctrl(net,u,plan)
    y=ad.forward(net,u['pos'],u['inputs'],ctl,len(plan),len(u['ctl']['teacher']))
    assert torch.equal(y[1],y[-1])
    if check:
        y2=ad.forward(net,u['pos'],u['inputs'],ctl,len(plan),len(u['ctl']['teacher']))
        assert torch.equal(y,y2)
    o=evaluate(y,plan)
    return dict(qid=r['qid'],image=r['src'],n=u['n'],m=u['m'],scores=o,ctl=u['ctl'],teacher_match=o['bf']['top']==u['ctl']['teacher'],
            order=hashlib.sha256(u['ord'].cpu().numpy().tobytes()).hexdigest(),dup=True,repeat=check)
@torch.inference_mode()
def main():
    job,name,tag,lo,hi=sys.argv[1:6]
    d=Path(job);d.mkdir(exist_ok=False);st=time.time();net,proc=ad.load(name)
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,scanner=sha(__file__),cube=sha(cube.__file__)))
    print('loaded',name,round(time.time()-st,1),flush=True)
    j=-1
    for j,r in enumerate(ad.iterate(tag,int(lo),int(hi))):
        z=run(net,proc,r,j==0)
        write(d/f'i{j:04d}.json',z)
        print(j,round(time.time()-st,1),z['n'],z['ctl']['native_replay_same'],z['teacher_match'],int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j+1,flush=True)
if __name__=='__main__':main()
