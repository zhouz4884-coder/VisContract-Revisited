"""CPU synthetic replay. No model data or labels. No generation quality claim."""
import os,sys
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from types import SimpleNamespace as Obj
from pathlib import Path
import q9_core as c,q9_run as run,q9_equal as eq,q9_safe as safe
torch.set_num_threads(1)
torch.manual_seed(48915)
class Cache:
    def __init__(self):self.old={}
class LM:
    def __call__(self,input_ids,past_key_values,position_ids,use_cache,return_dict):
        b,n=input_ids.shape
        expected=torch.arange(n).view(1,1,n)+int(position_ids[0,0,0])
        assert position_ids.shape==(3,b,n) and (position_ids==expected).all()
        hidden=(input_ids.float().unsqueeze(-1)/200+torch.linspace(0.,.95,128)).bfloat16()
        for i in range(28):
            q=((hidden+.03125*(i+1)).sin()[:,None,:,:]+torch.linspace(-.5,.5,28)[None,:,None,None]).bfloat16()
            k=q[:,::7].clone().contiguous()
            v=hidden[:,None].expand(-1,4,-1,-1).contiguous()
            if use_cache:
                if i in past_key_values.old:
                    old=past_key_values.old[i]
                    k=torch.cat([old[0],k],2);v=torch.cat([old[1],v],2)
                past_key_values.old[i]=(k,v)
            att=run.ATT['sdpa']
            o,_=att(Obj(layer_idx=i),q,k,v,attention_mask=None,scaling=128**-.5,dropout=0.)
            hidden=(hidden+o.mean(2)*.0625).bfloat16()
        return Obj(last_hidden_state=hidden,past_key_values=past_key_values)
def sdpa(mod,q,k,v,mask,**kw):
    assert kw['is_causal']==False
    a=q.float()@k.repeat_interleave(7,1).float().transpose(-1,-2)*kw['scaling']
    y=(a+mask.float()).softmax(-1)@v.repeat_interleave(7,1).float()
    assert torch.isfinite(y).all()
    return y.transpose(1,2).contiguous().bfloat16(),None
if __name__=='__main__':
    # Isolated process with a tiny nonparametric surrogate for interface and invariants only.
    run.tr.DynamicCache=Cache;run.NATIVE=sdpa
    n=24;s=3
    p=Obj(n=n,s=s,cut=n+s,start=11,emb=torch.randn(n,18),bank=[tuple(torch.randn(1,c.H,n+s,c.D,dtype=c.DT)for i in range(2))for j in range(c.L)])
    matrix=torch.randn(128,87,dtype=c.DT)
    m=Obj(lm=LM(),net=Obj(lm_head=lambda x:x@matrix),ends=list(range(87)),proc=Obj(tokenizer=Obj(decode=lambda x,**kw:'')))
    ids=torch.tensor([[1,2,7,8]])
    data=c.code_page(p)
    z,y=run.gen(m,p,ids);r=run.metrics(z)
    assert torch.isfinite(z).all() and y['steps']==1
    v=safe.probe(m,p,ids,y,z);assert v['vjp_same'] and v['vjp_abs']>0
    payments=eq.payload(p,data)
    with torch.no_grad():
        x,_=eq.shot(m,p,ids,True);y,_=eq.shot(m,p,ids,False)
        assert all(torch.equal(x[k],y[k])for k in x if not k.endswith('11'))
        t=eq.terms(y,False)
        assert all(abs(a['gamma']-a['Gkl']-a['R'])<1e-10 for a in t.values())
    print('joint CPU interface passed',len(z),'equal-cost arms',len(y),'equal bytes',payments['grid11'],'VJP positive',v['vjp_abs'])

