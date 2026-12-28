"""Greedy QA under the same frozen masks. K/V side factorial, allocation, and a same-input QK/V readout audit."""
from pathlib import Path
import math,os,sys,json,time,hashlib,torch
import adapters as ad,scan,rules
from adapters import t,b,a,write,sha
def moments(mod,k,v,q,K,V,mask,u,scale):
    # Exact teacher queries at image/classification boundary. Compare only one step locally.
    s,e=u['s'],u['e'];qh=q[0,:,-1:].float()
    H=K.size(1);g=qh.shape[0]//H;N=e-s
    scores=(qh.view(H,g,-1)@K[0].float().transpose(-1,-2))*scale
    A=scores.softmax(-1);pv=A[:,:,s:e];mass=pv.sum(-1)
    p=scores[:,:,s:e].softmax(-1);neff=p.square().sum(-1).reciprocal()
    val=V[0,:,s:e].float();dval=v.float()-val
    delta=pv@dval
    diag=pv.square()@dval.square().sum(-1,keepdim=True)
    actual=delta.square().sum(-1)
    err=(qh.view(H,g,-1)@(k.float()-K[0,:,s:e].float()).transpose(-1,-2))*scale
    aa=scores[:,:,s:e]
    gap=aa.topk(2,-1).values;gap=gap[...,0]-gap[...,1]
    stable=(aa.argmax(-1)==(aa+err).argmax(-1))
    # bound by actual range of logit errors, also a cheap norm-only worst-case criterion
    norm=qh.view(H,g,-1).norm(dim=-1)*(k.float()-K[0,:,s:e].float()).norm(dim=-1).amax(-1)[:,None]*scale
    tight=gap>(err.amax(-1)-err.amin(-1))+1e-4;loose=gap>2*norm+1e-4
    # true K-only probability shift, all tokens including changed denominator of non-image keys
    alt=scores.clone();alt[...,s:e]+=err
    anew=alt.softmax(-1);dk=(anew-A)@V[0].float()
    tv=(A-anew).abs().sum(-1)/2
    dims=['alpha','effective','maxprob','gap','switch','normsafe','rangesafe','violations','tv','verr','vdiag','kerr','dmag','interaction']
    vec=[mass.mean(),neff.median(),p.amax(-1).mean(),gap.median(),(~stable).float().mean(),
      loose.float().mean(),tight.float().mean(),((loose|tight)&~stable).float().sum(),tv.mean(),
      actual.mean(),diag.mean(),dk.square().sum(-1).mean(),dval.square().mean(),(dk*delta).sum(-1).mean()]
    return dims,torch.stack(vec)
class Runtime(scan.Ctrl):
    def __init__(self,net,u,plan,track):
        super().__init__(net,u,plan);self.track=track;self.data=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        z,w,K,V,_=self.core(mod,q,k,v,kw)
        if self.track and self.pre:
            x=self.u['blocks'][mod.layer_idx];n=self.u['n']
            self.dims,r=moments(mod,x[0][0],x[1][0],q,K,V,None,self.u,kw['scaling'])
            self.data.append(r)
        return z,w
def native(net,proc,r):
    cache,s,e,pos,ts,lg,vals=ad.make(net,proc,r);del cache
    ids=net.generate(**vals,do_sample=False,num_beams=1,repetition_penalty=1.,max_new_tokens=24,use_cache=True)
    seq=ids[0,vals['input_ids'].size(1):].tolist();limit=next((i for i,y in enumerate(seq) if y in net.stop_r5),len(seq))
    return dict(ids=seq[:limit],eos=limit<len(seq))
def generate(net,proc,u,plan,track,cap=24):
    bs=len(plan);ctrl=Runtime(net,u,plan,track);ts=u['ts']
    x=ts.expand(bs,-1);off=u['pos'];eos=torch.tensor(net.stop_r5,device='cuda')
    cache=t.DynamicCache();done=torch.zeros(bs,dtype=torch.bool,device='cuda')
    result=[];winner=None;metrics=None
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctrl
    try:
        for j in range(cap):
            ctrl.pre=j==0;pp=ad.position(net,off,x.shape[1],bs)
            out=net.model.language_model(input_ids=x,position_ids=pp,past_key_values=cache,use_cache=True,return_dict=True)
            off+=x.shape[1]
            scores=net.lm_head(out.last_hidden_state[:,-1,:]).float()
            if j==0:
                assert torch.isfinite(scores).all() and torch.equal(scores[1],scores[-1])
                winner=scores.argmax(-1)
                metrics=scan.evaluate(scores[:,None,:],plan)
            x=scores.argmax(-1,keepdim=True)
            result.append(x[:,0]);done|=(x==eos[None,:]).any(-1)
            if bool(done.all()):break
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
    ans={}
    for (name,_),ids in zip(plan,torch.stack(result,1).tolist()):
        L=next((j for j,i in enumerate(ids) if i in net.stop_r5),len(ids))
        ans[name]=dict(ids=ids[:L],text=proc.tokenizer.decode(ids[:L],skip_special_tokens=True).strip(),eos=L<len(ids))
    assert ans['full']==ans['repeat']
    if track:
        a=torch.stack(ctrl.data)
        assert torch.isfinite(a).all()
        obs=[dict(zip(ctrl.dims,v)) for v in a.tolist()]
    else:obs=None
    return ans,metrics,obs
def one(net,proc,r,rule,check):
    orig=native(net,proc,r) if check else None
    u=scan.pre(net,proc,r,1,False)
    plan=rules.plan(rule)
    # Preserve long images. Use sub-batches with a shared high control, no input resizing.
    if u['n']>6000:
        a={};m={};z=None
        extra=plan[2:-1]
        for i in range(0,len(extra),4):
            chunk=extra[i:i+4]
            chunk=chunk+[(f'pad{j}',0) for j in range(4-len(chunk))]
            curr=plan[:2]+chunk+plan[-1:]
            aa,mm,zz=generate(net,proc,u,curr,i==0)
            if i==0:z=zz
            else:
                for key in ('bf','full'):
                    assert aa[key]==a[key] and mm[key]==m[key]
            if check:
                a2,m2,_=generate(net,proc,u,curr,False)
                assert aa==a2 and mm==m2
            for key,r0 in aa.items():
                if not key.startswith('pad'):
                    a[key]=r0;m[key]=mm[key]
        assert len(a)==len(plan)
    else:a,m,z=generate(net,proc,u,plan,True)
    if check and u['n']<=6000:
        y,mm,_=generate(net,proc,u,plan,False)
        assert y==a and mm==m
    return dict(qid=r['qid'],image=r['src'],subbatch=bool(u['n']>6000),n=u['n'],m=u['m'],ctl=u['ctl'],metrics=m,output=a,obs=z,native=orig,
           first=bool(m['bf']['top']==u['ctl']['teacher']),dup=True,rep=check)
@torch.inference_mode()
def main(mode='task'):
    job,name,folder=sys.argv[1:4]
    if mode=='patch':
        import patch
        return patch.main()
    d=Path(job);d.mkdir(exist_ok=False);cfg=Path(folder)/'choice.json';rule=json.loads(cfg.read_text())
    start=time.time();net,proc=ad.load(name)
    assert net.G==rule['n']
    phases=os.getenv('R5_STUDY','doc:27:0,text:48:-1,info:48:-1').split(',')
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),rules=rule,choice=sha(cfg),
          schedule=rules.allocation(rule),schedule_code=sha(rules.__file__),inputs=phases,scanner=sha(scan.__file__)))
    j=0
    for phase in phases:
        tag,n,ix=phase.split(':');n=int(n);which=int(ix)
        for r in ad.iterate(tag,0,n,which):
            check=(r['idx']%12==0 and (which>=0 or j%2==0))
            if r['idx']==0:check=True
            val=one(net,proc,r,rule,check)
            val['set']=tag;val['index']=r['idx']
            write(d/f'i{j:04d}.json',val);j+=1
            print(j,tag,round(time.time()-start,2),val['first'],val['n'],int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j)
if __name__=='__main__':main()
