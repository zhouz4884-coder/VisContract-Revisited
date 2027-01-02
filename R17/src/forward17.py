"""Actual K/V cache construction and question-only decoding on a shared frozen evidence prefix."""
from read17 import *
import torch,transformers as tr,numpy as np,time,os,sys,traceback
from contextlib import contextmanager
def cache_of(xs):
    if xs is None:return None
    c=tr.DynamicCache()
    for i,(k,v) in enumerate(xs):c.update(k,v,i)
    return c
def join(x,y):return [(torch.cat((a,c),2),torch.cat((b,d),2))for (a,b),(c,d)in zip(x,y)]
def sub(xs,sl):return [(a[:,:,sl],b[:,:,sl])for a,b in xs]
def take(xs,ix):return [(a[ix],b[ix])for a,b in xs]
def fan(xs,n):return [(a.repeat_interleave(n,0),b.repeat_interleave(n,0))for a,b in xs]
def gap(xs,ys):
    return torch.stack([(a.float()-b.float()).abs().amax()for pair,ref in zip(xs,ys)for a,b in zip(pair,ref)]).amax().item()
def put(f,x):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    t=f.with_name(f.name+'.'+str(os.getpid())+'.part')
    with t.open('x',encoding='utf8')as g:json.dump(x,g,allow_nan=False,separators=(',',':'),default=lambda v:v.tolist())
    os.link(t,f);t.unlink()
def rd(p):return json.loads(Path(p).read_bytes())
class Model:
    def __init__(self,m):
        self.m=m;self.count=max(m.owners)+1
        self.tok=m.proc.tokenizer
        self.layers=len(m.owners)
        self.cap=m.info['cap']
        self.rope=0
        self.op=None
    def hook(self,mod,q,k,v,mask=None,**kw):
        if 'attention_mask'in kw:
            assert mask is None
            mask=kw.pop('attention_mask')
        j=getattr(mod,'layer_idx',None)
        if j is None or j>=self.layers or self.m.lm.layers[j].self_attn is not mod:
            return self.m.orig(mod,q,k,v,mask,**kw)
        if self.hide is not None:
            a,b,offset=self.hide
            assert mask is not None and k.size(2)==self.o.n
            mask=mask.clone();mask[:,:,offset:,a:b]=torch.finfo(mask.dtype).min
        self.visits+=1
        out,w=self.m.orig(mod,q,k,v,mask,**kw)
        if self.op is not None:
            out=self.op(self,mod,j,q,k,v,mask,kw,out,w)
        return out,w
    @contextmanager
    def hooks(self,hide=None,op=None):
        self.hide=hide;self.op=op;self.visits=0
        if hide is not None or op is not None:self.m.mod.eager_attention_forward=self.hook
        try:
            yield
            if hide is not None or op is not None:assert self.visits==self.layers
        finally:
            self.m.mod.eager_attention_forward=self.m.orig;self.op=None
    def step(self,x,xs=None,extra=None,hide=None,op=None):
        pars=dict(input_ids=x,past_key_values=cache_of(xs),use_cache=True,return_dict=True)
        with self.hooks(hide,op):
            if extra:
                result=self.m.net.model(**pars,**extra)
                if self.m.tag=='Q':
                    r=result.rope_deltas
                    assert r.eq(r[0]).all()
                    self.rope=int(r[0,0])
                else:self.rope=0
            else:
                if self.m.tag=='Q' and self.rope:
                    pos=torch.arange(x.size(1),device=x.device)+xs[0][0].shape[2]+self.rope
                    pars['position_ids']=pos[None,None].expand(3,x.size(0),-1)
                result=self.m.lm(**pars)
        ck=[(t.keys,t.values)for t in result.past_key_values.layers[:self.count]]
        assert len(ck)==self.count
        return result.last_hidden_state[:,-1:],ck
    def encode(self,o,blocked=False,segment=False):
        self.o=o
        self.rope=0
        if segment:
            _,h=self.step(o.pre[:,:o.v0],extra=o.ext)
            _,ck=self.step(o.pre[:,o.v0:],h,hide=(o.p0,o.v0,0)if blocked else None)
        else:
            _,ck=self.step(o.pre,extra=o.ext,hide=(o.p0,o.v0,o.v0)if blocked else None)
        assert all(k.size(2)==o.n for k,v in ck)
        return ck
    def logits(self,h):
        z=self.m.net.lm_head(h)
        if self.cap:z=torch.tanh(z/self.cap)*self.cap
        return z[:,0].float()
    def generate(self,x,cache,limit,op=None,return_z=False):
        if self.o.cand is not None and x.size(1)>1:
            _,cache=self.step(x[:,:-1],cache);x=x[:,-1:]
        h,ck=self.step(x,cache,op=op)
        z=self.logits(h)
        assert torch.isfinite(z).all()
        done=torch.zeros(len(z),device='cuda',dtype=torch.bool)
        ids=[];next_id=z.argmax(1)
        for tick in range(limit):
            ids.append(next_id)
            for eos in self.m.eos:done|=next_id.eq(eos)
            if tick+1>=limit or done.all():break
            h,ck=self.step(next_id[:,None],ck)
            next_id=self.logits(h).argmax(-1)
        raw=torch.stack(ids,1).tolist()
        end=[next((i for i,t in enumerate(s) if t in self.m.eos),None)for s in raw]
        answers=[self.tok.decode(s[:k],skip_special_tokens=False,clean_up_tokenization_spaces=False) for s,k in zip(raw,end)]
        return dict(answers=answers,stopped=[k is not None for k in end],tokens=[a[:k+1]if k is not None else a for a,k in zip(raw,end)],
            scores=z[:,self.o.cand].double().tolist()if self.o.cand is not None else None,
            z=z if return_z else None)
    def ask(self,cache,op=None,limit=None,return_z=False):
        o=self.o
        n=cache[0][0].size(0)
        if o.cand is None:
            assert op is None
            cases=[self.generate(torch.tensor([q]*n,device='cuda'),cache,limit or 24,return_z=return_z) for q in o.q]
            items=[{k:[x[k][j]for x in cases] for k in ('answers','stopped','tokens')}for j in range(n)]
            for item in items:item.update(scores=None)
            return items,torch.stack([x['z']for x in cases],1) if return_z else None
        x=torch.tensor(o.q,device='cuda').repeat(n,1)
        ans=self.generate(x,fan(cache,len(o.q)),limit or 8,op,return_z=return_z)
        return [{k:ans[k][3*j:3*j+3]for k in ('answers','stopped','tokens','scores')}for j in range(n)],ans['z']
def transplant(receiver,source,targets,kind=0,normref=None):
    result=[];power=[]
    for (k,v),(a,b)in zip(receiver,source):
        x=(k,v)[kind]; y=(a,b)[kind][:,:,targets]
        if normref is not None:
            step=y.float()-x[:,:,targets].float()
            ref=normref[len(result)][kind][:,:,targets].float()-x[:,:,targets].float()
            l2=lambda a:a.flatten(1).norm(dim=1)[:,None,None,None]
            y=(x[:,:,targets].float()+step*l2(ref)/l2(step).clamp_min(1e-20)).to(x.dtype)
        z=x.clone();z[:,:,targets]=y
        power.append((x[:,:,targets].float()-y.float()).square().flatten(1).sum(-1))
        result.append((k,z) if kind else(z,v))
    return result,torch.stack(power).sum(0).sqrt()
