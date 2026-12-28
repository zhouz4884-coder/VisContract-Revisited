"""Frozen layout comparison of decoders and simple re-encoding baselines. Self-contained weight-only constants.
This experiment is a batched causal mask diagnostic, not a file or runtime speed benchmark."""
from pathlib import Path
import time,json,math,os,sys,torch
import family6,fit_code,posterior as post,rules,adapters3 as ad,scan
from adapters3 import t,b,a,sha,write,DT
tags=['bf','raw','mean','fit','taylor','opposite','ls3','ls3kv','ls3v','count','naive','count_v','count_both','plus','copy']
def prepare(net,proc,r,chosen,tab,short):
    cache,s,e,pos,ts,native,vals=ad.make(net,proc,r)
    del vals
    n=e-s;m=math.ceil(n/16)
    features,ok,_=a.feats(cache,s,e,torch.float32)
    order=a.block(features,ok,[m]).sort().values
    del features
    states=[]
    for layer,(k,v) in enumerate(cache):
        islow=layer//net.group in chosen
        def select(x):
            y=x[0,:,s:e].contiguous()
            return y.index_select(1,order) if islow else y
        x=select(k);y=select(v)
        c,a0,step=post.codes(x)
        x0=(a0+step*c.float()).to(DT)
        mu,var=post.decode(c,a0,step,tab['mean'][layer])
        table=torch.stack([tab['fit'][layer],tab['fit'][layer]*0],-1)
        fit,_=post.decode(c,a0,step,table)
        vc,vm,vraw=b.codec(y,2,128,False);y0=b.expand(vc,vm,2,128,False)
        xls=post.fitted(x,c,3)
        vls=post.fitted(y.transpose(1,2).contiguous(),vraw.transpose(1,2).contiguous(),3).transpose(1,2).contiguous()
        if layer==0 or short:
            assert torch.equal(x0,b.expand(*b.codec(x,2,128,True)[:2],2,128,True))
            assert torch.isfinite(xls).all() and torch.isfinite(vls).all()
        count=post.count_mean(c,a0,step)
        naive=(a0+step*(c.float()+.25*(c==0)-.25*(c==3))).to(DT)
        spread=vm.index_select(2,torch.arange(y.size(-1),device=y.device)//128).float()
        shift,width=spread.unbind(-1)
        count_v=post.count_mean(vraw.transpose(1,2),shift.transpose(1,2),width.transpose(1,2)).transpose(1,2).contiguous()
        states.append(dict(K=[x0,mu,fit,xls,count,naive],V=[y0,vls,count_v],var=var.to(DT),rows=x.shape[1]))
    return dict(cache=cache,s=s,e=e,pos=pos,ts=ts,n=n,m=m,states=states,native=native)
class Reader:
    def __init__(self,net,u,arms):self.net=net;self.u=u;self.arms=arms
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        l=mod.layer_idx;u=self.u;s=u['s'];e=u['e'];z=u['states'][l];n=z['rows'];b=len(self.arms)
        def cat(side,current):
            src=u['cache'][l][side]
            y=torch.cat((src.expand(b,-1,-1,-1),current),2)
            for i,key in enumerate(self.arms):
                if key=='bf':continue
                if side==0:y[i,:,s:s+n]=z['K'][{'mean':1,'fit':2,'taylor':1,'opposite':1,'ls3':3,'ls3kv':3,'count':4,'naive':5,'count_both':4,'plus':1}.get(key,0)]
                else:y[i,:,s:s+n]=z['V'][2 if key in ('count_v','count_both') else int(key in ('ls3v','ls3kv'))]
            return y
        K=cat(0,k);V=cat(1,v)
        H,Q=q.shape[1:3];N=K.size(2);h=K.size(1)
        mask=ad.mask(self.net,b,Q,N,Q)
        if n<e-s:
            assert self.arms[0]=='bf'
            mask[1:,:,:,s:s+n]=math.log((e-s)/n)
            mask[1:,:,:,s+n:e]=-torch.inf
        if any(t in self.arms for t in ('taylor','opposite','plus')):
            mask=mask.expand(-1,H,-1,-1).contiguous()
            def proj(q0,key):
                return (q0.reshape(h,-1,q0.size(-1))@key.float().transpose(-1,-2)).view(H,Q,-1)
            for key in ('taylor','opposite','plus'):
                if key not in self.arms:continue
                i=self.arms.index(key);q0=q[i].float()*kw['scaling']
                p=(proj(q0,K[i])+mask[i].float()).softmax(-1)[:,:,s:s+n]
                var=proj(q0.square(),z['var'])
                add=(.5-p)*var
                if key=='opposite':add=-add
                if key=='plus':add=.5*var
                mask[i,:,:,s:s+n]=(mask[i,:,:,s:s+n].float()+add).to(DT)
        return t.ORIG(mod,q,K,V,mask,**kw)
def infer(net,proc,u,arms):
    assert arms[:2]==['bf','raw'] and arms[-1]=='copy'
    ts=u['ts'];b=len(arms);ctrl=Reader(net,u,arms);off=u['pos']
    cache=t.DynamicCache();x=ts.expand(b,-1);eos=torch.tensor(net.stop_r5,device='cuda');done=torch.zeros(b,dtype=torch.bool,device='cuda')
    outputs=[];metrics=None
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctrl
    try:
        for j in range(24):
            pos=ad.position(net,off,x.size(1),b)
            h=net.model.language_model(input_ids=x,past_key_values=cache,position_ids=pos,use_cache=True,return_dict=True)
            off+=x.size(1);z=net.lm_head(h.last_hidden_state[:,-1,:]).float()
            if j==0:
                assert torch.equal(z[1],z[-1])
                metrics=scan.evaluate(z[:,None,:],[(k,0) for k in arms])
                same=bool(z[0].argmax()==u['native'].argmax())
            x=z.argmax(-1,keepdim=True);outputs.append(x[:,0]);done|=(x==eos[None,:]).any(-1)
            if done.all():break
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
    ans={}
    for k,seq in zip(arms,torch.stack(outputs,1).tolist()):
        n=next((j for j,y in enumerate(seq) if y in net.stop_r5),len(seq))
        ans[k]=dict(text=proc.tokenizer.decode(seq[:n],skip_special_tokens=True).strip(),ids=seq[:n],eos=n<len(seq))
    assert ans['copy']==ans['raw']
    return ans,metrics,same
def one(net,proc,r,chosen,table):
    u=prepare(net,proc,r,chosen,table,r['idx']==0)
    if u['n']<=3400:
        a,m,f=infer(net,proc,u,tags)
        if r['idx']==0:assert (a,m,f)==infer(net,proc,u,tags)
    else:
        parts=[tags[:2]+['mean','fit','taylor','opposite','copy'],tags[:2]+['ls3','ls3kv','ls3v','plus','copy'],tags[:2]+['count','naive','count_v','count_both','copy']]
        a={};m={}
        for j,arm in enumerate(parts):
            y,z,f=infer(net,proc,u,arm)
            if j:
                for k in ['bf','raw']:assert a[k]==y[k] and m[k]==z[k]
            for k in arm:
                if k in tags:a[k]=y[k];m[k]=z[k]
    assert set(tags)==set(a)==set(m)
    return dict(qid=r['qid'],image=r['src'],ordinal=r['idx'],output=a,metrics=m,first=f,N=u['n'],dup=True)
@torch.inference_mode()
def main():
    job,name,cal=sys.argv[1:4];d=Path(job);d.mkdir(exist_ok=False);st=time.time()
    cfg=Path(cal)/'choice.json';w=rules.allocation(json.loads(cfg.read_bytes()))
    net,proc=ad.load(name);assert net.G==w['n'] and name!='pali'
    table=fit_code.calibrate(net,proc)
    sets=os.getenv('R5_CODE','doc:27,text:24,info:48,chart:64').split(',')
    info={k:(v.tolist() if torch.is_tensor(v) else v)for k,v in table.items()}
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),fit_code=sha(fit_code.__file__),post=sha(post.__file__),table=info,
                choice=sha(cfg),layout=w,sets=sets,arms=tags,table4=table['fit'].numel()*4))
    print('calibrated',round(time.time()-st,1),float(table['fit'].abs().max()),flush=True)
    j=0
    for key in sets:
        label,n=key.split(':')
        for r in ad.iterate(label,0,int(n)):
            assert r['src'] not in table['cal']
            v=one(net,proc,r,w['policies']['weighted'],table);v['set']=label
            write(d/f'i{j:04d}.json',v);j+=1
            print(j,label,round(time.time()-st,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j)
if __name__=='__main__':main()