"""Disentangle row omission, regrouping, score offset, rank prior, and support size."""
from pathlib import Path
import time,math,sys,json,os,torch
import family6,adapters3 as ad,scan,cube
from adapters3 import sha,write,a
modes=['base','gather','bf16','uncorrected','uniform','double']
class Ctrl(scan.Ctrl):
    def __init__(self,net,u,plan,mode):
        super().__init__(net,u,plan);self.mode=mode
    def core(self,mod,q,k,v,kw):
        # Same as scan.Ctrl, with the mass-offset switch significant only in the uncorrected control.
        u=self.u;i=mod.layer_idx;g=i//self.net.group
        if i==0:self.masks={};self.flag=[((self.bits>>h)&1).bool().reshape(-1,1,1,1)for h in range(self.G)]
        K=self.state(i,g,0,k);V=self.state(i,g,1,v)
        if g not in self.masks:
            f=ad.mask(self.net,q.shape[0],q.shape[2],K.size(-2),self.nq if self.pre else 0)
            if self.mode!='uncorrected':f[:,:,:,u['s']:u['s']+u['m']]=self.flag[g]*math.log(u['n']/u['m'])
            f[:,:,:,u['s']+u['m']:u['e']].masked_fill_(self.flag[g],-torch.inf)
            self.masks[g]=f
        m=self.masks[g]
        z,w=ad.t.ORIG(mod,q,K,V,m,**kw)
        return z,w,K,V,m
def make(u,mode):
    if mode in ('base','uncorrected'):return u
    cache=u['cache'];n,m,s,e=[u[k] for k in ('n','m','s','e')]
    out=dict(u)
    if mode in ('bf16','gather'):
        def pair(k,j,x):
            high=x[0,:,s:e] if mode=='bf16' else u['blocks'][k][j][0]
            y=high.index_select(1,u['ord'])
            return high,torch.nn.functional.pad(y,(0,0,0,n-m))
        out['blocks']=[[pair(k,i,t)for i,t in enumerate(v)]for k,v in enumerate(cache)]
    else:
        if mode=='double':
            mm=math.ceil(n/8);features,ok,_=a.feats(cache,s,e,torch.float32)
            ids=a.block(features,ok,[m,mm])
            assert torch.equal(ids[:m].sort().values,u['ord'])
            ids=ids.sort().values;out['m']=mm
        elif mode=='uniform':ids=((torch.arange(m,device='cuda')+.5)*n/m).long()
        else:raise ValueError(mode)
        out['blocks']=cube.compressed(cache,s,e,ids)
    return out
def trial(net,proc,r,pred,last):
    u=scan.pre(net,proc,r,4,False)
    tests=[('bf',0),('high',0)];look={}
    for name,(i,j) in [('pred',pred),('tail',last)]:
        x,y=1<<i,1<<j;look[name]=[0,x,y,x|y]
        for v in [x,y,x|y]:
            if (str(v),v) not in tests:tests.append((str(v),v))
    tests+= [('dup',0)]
    T=len(u['ctl']['teacher']);data={};ref=None
    for mode in modes:
        view=make(u,mode)
        def call(ctrl):return ad.forward(net,u['pos'],u['inputs'],ctrl,len(tests),T)
        y=call(Ctrl(net,view,tests,mode))
        if r['idx'] in (0,12) and mode=='base':
            assert torch.equal(y,call(scan.Ctrl(net,view,tests)))
        assert torch.equal(y[1],y[-1])
        if mode=='base':ref=y[:2].clone()
        if mode=='bf16':assert torch.equal(y[0],y[1]) and torch.equal(y[0],ref[0])
        else:assert torch.equal(y[:2],ref)
        lp=y.float().log_softmax(-1);kl=(lp[0].exp()*(lp[0]-lp)).sum(-1).clamp_min(0)
        assert torch.isfinite(kl).all()
        cost={v:k for (_,v),k in zip(tests[1:-1],kl[1:-1].tolist())}
        data[mode]={name:[cost[x] for x in ids]for name,ids in look.items()}
        del view
    return dict(src=r['src'],qid=r['qid'],N=u['n'],ordinal=r['idx'],cost=data,control=True)
@torch.inference_mode()
def main():
    name,model,cal=sys.argv[1:4];d=Path(name);d.mkdir(exist_ok=False)
    cfg=Path(cal)/'choice.json';pairs=json.loads(cfg.read_bytes())['pairs']
    net,proc=ad.load(model);st=time.time()
    sets=['cal:12:32','doc:0:27','chart:0:32']
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,choice=sha(cfg),pairs=pairs,script=sha(__file__),scanner=sha(scan.__file__),sets=sets,modes=modes))
    j=0
    for phase in sets:
        tag,lo,hi=phase.split(':')
        for r in ad.iterate(tag,int(lo),int(hi)):
            z=trial(net,proc,r,pairs['proposed'],pairs['tail']);z['set']=tag
            write(d/f'i{j:04d}.json',z);j+=1;print(j,tag,round(time.time()-st,1),flush=True)
    assert j==79
    print('completed',j)
if __name__=='__main__':main()