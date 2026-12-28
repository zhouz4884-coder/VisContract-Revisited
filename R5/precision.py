"""All-image K vs V precision allocation at equal bits. Single reference pass calibrates per-layer actions."""
from pathlib import Path
import sys,math,json,os,time,torch
import torch.nn.functional as F
import adapters as ad, tasks
from adapters import t,b,a,DT,write,sha
def code3(y,key):
    # Per group affine, same policy as b.codec, explicitly pack and unpack 3 bit planes.
    x=y.float().transpose(1,2) if key else y.float()
    size=x.shape[-1];pad=(-size)%128
    if pad:x=torch.cat([x,x[...,-1:].expand(*x.shape[:-1],pad)],-1)
    z=x.reshape(*x.shape[:-1],-1,128)
    lo=z.amin(-1);scale=(z.amax(-1)-lo)/7
    raw=((z-lo[...,None])/scale[...,None].clamp_min(1e-12)).round().clamp(0,7).byte().flatten(-2)[...,:size]
    if key:raw=raw.transpose(1,2);lo=lo.transpose(1,2);scale=scale.transpose(1,2)
    metadata=torch.stack((lo,scale),-1).half().float()
    q=None
    for i in range(3):
        plane=b.pack_codes((raw>>i)&1,1)
        old=b.unpack_codes(plane,1)<<i
        q=old if q is None else q|old
    if key:mm=metadata.index_select(1,torch.arange(q.size(1),device=q.device)//128)
    else:mm=metadata.index_select(2,torch.arange(q.size(2),device=q.device)//128)
    return (mm[...,0]+q.float()*mm[...,1]).to(DT)
def quant(y,key,bits):
    if bits==3:return code3(y,key)
    z,m,_=b.codec(y,2,128,key)
    return b.expand(z,m,2,128,key)
def states(net,proc,r):
    cache,s,e,pos,ts,native,vals=ad.make(net,proc,r)
    n=e-s;variants=[]
    for k,v in cache:
        x=k[0,:,s:e].contiguous();y=v[0,:,s:e].contiguous()
        variants.append({2:(quant(x,True,2),quant(y,False,2)),3:(quant(x,True,3),quant(y,False,3))})
    return dict(cache=cache,s=s,e=e,pos=pos,ts=ts,n=n,states=variants,native=native)
class Local:
    def __init__(self,net,u):self.net=net;self.u=u;self.score=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;u=self.u;z=u['states'][i];s=u['s'];e=u['e']
        kfull,vfull=u['cache'][i];nq=q.size(2)
        K=torch.cat([kfull,k],2);V=torch.cat([vfull,v],2)
        m=ad.mask(self.net,1,nq,K.size(2),nq)
        out,w=t.ORIG(mod,q,K,V,m,**kw)
        def eval1(bits1,bits2):
            x=K.clone();y=V.clone();x[0,:,s:e]=z[bits1][0];y[0,:,s:e]=z[bits2][1]
            return t.ORIG(mod,q,x,y,m,**kw)[0]
        choices=[eval1(3,2),eval1(2,3)]
        a=torch.cat([out]+choices,0).reshape(3,nq,-1)
        # identical output projection, no learned gain or answer signal
        a=F.linear(a,mod.o_proj.weight).float()
        error=(a[1:]-a[0:1]).square().sum((1,2))/a[0].square().sum().clamp_min(1e-12)
        self.score.append(error)
        return out,w
class Runtime:
    def __init__(self,net,u,assign):
        self.u=u;self.net=net;self.assign=assign;self.pre=True
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        l=mod.layer_idx;u=self.u;s=u['s'];e=u['e']
        def make(y,side):
            src=u['cache'][l][side]
            all=torch.cat([src.expand(y.size(0),-1,-1,-1),y],2)
            for i,parts in enumerate(self.assign):
                if parts is not None:all[i,:,s:e]=u['states'][l][parts[l][side]][side]
            return all
        K=make(k,0);V=make(v,1);L=k.size(2)
        mask=ad.mask(self.net,len(q),q.size(2),K.size(2),q.size(2) if self.pre else 0)
        return t.ORIG(mod,q,K,V,mask,**kw)
def call(net,proc,r,plans,check):
    u=states(net,proc,r);names=list(plans)
    def go():
        ctl=Runtime(net,u,list(plans.values()))
        ts=u['ts'];count=len(names);x=ts.expand(count,-1);offset=u['pos']
        cache=t.DynamicCache();eos=torch.tensor(net.stop_r5,device=x.device)
        done=torch.zeros(count,dtype=torch.bool,device=x.device);ips=[]
        t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctl
        try:
            for j in range(24):
                ctl.pre=j==0
                p=ad.position(net,offset,x.size(1),count)
                h=net.model.language_model(input_ids=x,position_ids=p,past_key_values=cache,use_cache=True,return_dict=True)
                offset+=x.size(1);score=net.lm_head(h.last_hidden_state[:,-1,:]).float()
                if j==0:
                    assert torch.equal(score[1],score[-1])
                    ref=bool(score[0].argmax()==u['native'].argmax())
                x=score.argmax(-1,keepdim=True);ips.append(x[:,0])
                done|=(x==eos[None,:]).any(-1)
                if bool(done.all()):break
        finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
        out={}
        for name,seq in zip(names,torch.stack(ips,1).tolist()):
            n=next((r for r,x in enumerate(seq) if x in net.stop_r5),len(seq))
            out[name]=dict(ids=seq[:n],text=proc.tokenizer.decode(seq[:n],skip_special_tokens=True).strip(),eos=n<len(seq))
        assert out['all22']==out['copy']
        return out,ref
    y,first=go()
    if check:assert (y,first)==go()
    return dict(qid=r['qid'],output=y,src=r['src'],ordinal=r['idx'],N=u['n'],first=first,duplicate=True)
@torch.inference_mode()
def main():
    job,name=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    net,proc=ad.load(name);st=time.time()
    errors=[]
    for r in ad.iterate('cal',0,12):
        u=states(net,proc,r);ctl=Local(net,u)
        lg=ad.forward(net,u['pos'],u['ts'],ctl)
        seen=torch.stack(ctl.score)
        assert torch.isfinite(seen).all() and len(seen)==net.L
        errors.append(seen.cpu())
        del u,ctl,lg
    err=torch.stack(errors)
    # Use equal per-page weighting and the same normalized cost at every layer.
    def pair(x):return (3,2) if x==0 else (2,3)
    alloc=[pair(j) for j in err.mean(0).argmin(1).tolist()]
    rev=[z[::-1] for z in alloc]
    plans=dict(bf=None,all22=[(2,2)]*net.L,K3=[(3,2)]*net.L,V3=[(2,3)]*net.L,adaptive=alloc,reverse=rev,all33=[(3,3)]*net.L,copy=[(2,2)]*net.L)
    studies=os.getenv('R5_PRECISE','doc:27,text:24,info:48,chart:64').split(',')
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),assignment=alloc,
                  errors=err.tolist(),sets=studies))
    print('assigned',alloc.count((3,2)),net.L,flush=True)
    j=0
    for part in studies:
        tag,n=part.split(':')
        for r in ad.iterate(tag,0,int(n)):
            z=call(net,proc,r,plans,r['idx']==0);z['dataset']=tag
            write(d/f'i{j:04d}.json',z);j+=1
            print(j,tag,round(time.time()-st,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j)
if __name__=='__main__':main()
