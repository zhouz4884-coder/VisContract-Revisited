"""R16 model adapter. No task answers. All caches index physical writers, not sharing readers."""
import torch, transformers as tr, time,sys,json,os,math,hashlib,copy
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import contextmanager
import torch.nn.functional as F
from edits16 import edits,cal

def clone(x):return [(k.clone(),v.clone())for k,v in x]
def take(x,ix):
    return [(k[ix],v[ix])for k,v in x]
def diff(a,b,sl=slice(None)):
    return torch.stack([(x[:,:,sl].float()-y[:,:,sl].float()).abs().amax() for u,v in zip(a,b) for x,y in zip(u,v)]).amax().item()
def cat(x,y):return [(torch.cat((a,c),2),torch.cat((b,d),2))for (a,b),(c,d) in zip(x,y)]
def fan(x):return [(k.repeat_interleave(4,0),v.repeat_interleave(4,0))for k,v in x]
def cut(x,n):return [(k[:,:,:n],v[:,:,:n])for k,v in x]
def state(xs):
    if xs is None:return None
    # No sliding eviction in these short experiments. Layer masks are still honored.
    c=tr.DynamicCache()
    for i,(k,v)in enumerate(xs):c.update(k,v,i)
    return c
def fromstate(c,n):
    return [(l.keys,l.values)for l in c.layers[:n]]
def sparse(z):return z.detach().float().cpu().tolist()
def sig(x):return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
def summaries(xs):
    return [sig(a) for layer in xs for a in layer]
def thash(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def pos(n,b,start,rope):
    x=torch.arange(start,start+n,device='cuda').view(1,n)
    if rope is not None:
        x=x+rope
        return x[None,:,:].expand(3,b,n)
    return x
class Engine:
    def __init__(self,m):
        self.m=m
        self.count=max(m.owners)+1
        self.scale=1
        self.masks={}
        self.slot=None
        self.mode='text'
        self.inds=list(range(self.count))
        self.pad=0
        self.cap=m.info['cap']
        self.sel=None
        self.offsets=None
        self.records={}
        self.diag={}
        self.seen=0
        self.vjp=False
        self.rope=None
        self.check=False
        self.queries=[]
    def set(self,o,items):
        self.o=o;self.items=items;self.B=len(items)
        self.cand=torch.tensor(o['cand'],device='cuda')
        self.ids=o['ids']
        self.fr,self.fq=o['focus_rows'],o['focus_questions']
        self.code=o['code'];self.ix=torch.tensor(self.code,dtype=torch.long,device='cuda')
        self.mirror=torch.arange(self.B,device='cuda')^2
        self.q=o['question'].flatten(0,1);self.n=o['prefix'].shape[1]
        self.hid={}
    def score(self,h):
        z=self.m.net.lm_head(h[:,-1:])
        if self.cap:z=torch.tanh(z/self.cap)*self.cap
        return z[:,0].float()
    def hook(self,mod,q,k,v,mask=None,**kw):
        if 'attention_mask'in kw:
            assert mask is None
            mask=kw.pop('attention_mask')
        # Only text attention, leave the original vision implementation and native mask intact.
        if not hasattr(mod,'layer_idx') or not hasattr(mod,'o_proj'):
            return self.m.orig(mod,q,k,v,mask,**kw)
        l=mod.layer_idx
        if getattr(self.m.lm.layers[l],'self_attn',None) is not mod:return self.m.orig(mod,q,k,v,mask,**kw)
        self.seen+=1
        if self.cuts:
            assert k.shape[2]==self.expected_len,(k.shape,self.expected_len)
            if mask is None:
                assert q.shape[2]==1
                mask=q.new_zeros(1,1,q.shape[2],k.shape[2])
            mask=mask.clone()
            for a,b,i,j in self.cuts:mask[:,:,a:b,i:j]=torch.finfo(mask.dtype).min
        out,w=self.m.orig(mod,q,k,v,mask,**kw)
        if self.capture is None or (self.capture!='all' and self.capture!=l):return out,w
        assert q.shape[2]==1 and k.shape[2]==self.expected_len
        assert not kw.get('dropout',0) and not kw.get('softcap',None)
        scale=float(kw.get('scaling',mod.scaling))
        kk=k.repeat_interleave(mod.num_key_value_groups,1)
        raw=(q@kk.transpose(-2,-1))*scale
        if mask is not None:raw=raw+mask[...,:k.shape[2]]
        probs=raw.softmax(-1,dtype=torch.float32)
        L=raw[:,:,0,self.ix].unflatten(0,(self.B,4))
        W=w[:,:,0,self.ix].unflatten(0,(self.B,4))
        W32=probs[:,:,0,self.ix].unflatten(0,(self.B,4))
        inv=(W32.to(w.dtype)!=W).any()
        self.replay.append(inv)
        good=(L>-1.e8).all()
        data=dict(L=L.detach(),W=W.detach(),W32=W32.detach(),good=good.detach(),scale=scale)
        if l==self.sel or self.check:
            K=kk[:,:,self.ix,:]
            V=v.repeat_interleave(mod.num_key_value_groups,1)[:,:,self.ix,:]
            self.replay.extend([(a.ne(a[::4].repeat_interleave(4,0))).any()for a in (K,V)])
            if l==self.sel:
                # Never switch to a 4x4 GEMM for the live QK interventions.
                donoridx=torch.arange(len(q),device=q.device)^8
                qs=q.index_select(0,donoridx);ks=kk.index_select(0,donoridx)
                def score_like(x,y):
                    s=(x@y.transpose(-1,-2))*scale
                    if mask is not None:s=s+mask[...,:y.shape[2]]
                    return s[:,:,0,self.ix].unflatten(0,(self.B,4))
                data['liveblocks']=(score_like(q,kk),score_like(qs,kk),score_like(q,ks),score_like(qs,ks))
            data.update(Q=q[:,:,0].unflatten(0,(self.B,4)).detach(),K=K[::4].detach(),V=V[::4].detach())
        self.records[l]=data
        return out,w
    @contextmanager
    def tap(self,n,cuts=(),capture=None,delta=None,grad=False):
        self.cuts=cuts;self.capture=capture;self.expected_len=n
        use=bool(cuts or capture is not None)
        m=self.m
        handle=None;self.seen=0
        if use:m.mod.eager_attention_forward=self.hook
        def post(mod,args,out):
            a=out
            if delta is not None:
                assert a.shape==delta.shape
                a=(a.float()+delta).to(out.dtype)
            if grad:a=a.detach().requires_grad_(True)
            self.post=a
            return a
        if grad or delta is not None:
            handle=m.lm.layers[self.sel].self_attn.o_proj.register_forward_hook(post)
        try:
            yield
            if use:assert self.seen==len(m.lm.layers),(self.seen,len(m.lm.layers))
        finally:
            if use:m.mod.eager_attention_forward=m.orig
            if handle:handle.remove()
    def prefix(self,mode='N'):
        o=self.o; n=self.n
        cuts=[]
        a,b=o['p']
        if mode=='W0':cuts=[(b,n,a,b)]
        elif mode.startswith('B'):
            (s,t),(u,v)=o['bridge']; assert s==b and t==u and v==o['v'][0]
            cuts=[(v,n,a,v)]
            if mode=='Bcut':cuts.extend([(s,t,a,b),(u,v,a,b)])
            elif mode=='Bone':cuts.append((u,v,s,t))
            else:cuts.append((u,v,a,b))
        full=o['prefix'];extra=o['extra']
        with self.tap(n,cuts):
            if extra:
                out=self.m.net.model(input_ids=full,use_cache=True,return_dict=True,**extra)
                self.rope=(out.rope_deltas.detach() if self.m.tag=='Q' else None)
            else:
                self.rope=None
                out=self.m.lm(input_ids=full,use_cache=True,return_dict=True)
        xs=fromstate(out.past_key_values,self.count)
        assert len(xs)==self.count and all(k.shape[2]==n for k,v in xs)
        return xs
    def step(self,x,cache,cuts=(),capture=None,delta=None,grad=False):
        start=cache[0][0].shape[2];end=start+x.shape[1]
        rope=None if self.rope is None else self.rope.repeat_interleave(4,0)
        with self.tap(end,cuts,capture,delta,grad):
            out=self.m.lm(input_ids=x,position_ids=pos(x.shape[1],x.shape[0],start,rope),
                past_key_values=state(cache),use_cache=True,return_dict=True)
        return out.last_hidden_state,fromstate(out.past_key_values,self.count)
    def hide(self,label):
        o=self.o;a,b=o['p']
        if label=='R0':return [(0,None,a,b)]
        if label=='Bdirect':return [(0,None,b,o['v'][0])]
        if label=='Bt':return [(0,None,a,o['bridge'][1][0])]
        return []
    def ask(self,xs,hide=''):
        self.query_mask=self.hide(hide)
        return self.step(self.q[:,:-1],fan(xs),self.query_mask)[1]
    def end(self,ck,capture=None,delta=None,grad=False):
        if capture is not None:self.records={};self.replay=[]
        self.post=None
        with torch.set_grad_enabled(grad):
            h,new=self.step(self.q[:,-1:],ck,self.query_mask,capture=capture,delta=delta,grad=grad)
            z=self.score(h)
            if grad:
                cand=z[:,self.cand].unflatten(0,(self.B,4))
                per=cand.gather(-1,self.ids[:,None,self.fr].expand(-1,4,-1))
                f=(per[:,self.fq,0]-per[:,self.fq,1]).sum()
                self.gradient=torch.autograd.grad(f,self.post,retain_graph=False)[0].detach().float().view(self.B,4,-1)
                self.post=self.post.detach()
        if capture is not None:
            assert len(self.records)==(len(self.m.lm.layers)if capture=='all'else 1)
            if torch.stack(self.replay).any().item():raise RuntimeError('cache, native probabilities or question isolation failed')
        return z.detach(),[(k.detach(),v.detach())for k,v in new]
    def decode(self,z,ck):
        assert torch.isfinite(z).all()
        z=z.float()
        first=z.argmax(-1)
        large=z.topk(2,dim=-1).values
        codes=z[:,self.cand]
        mask=z.clone()
        mask[:,self.cand]=-torch.inf
        other,oi=mask.max(-1)
        eos=self.m.eos
        x=first;seq=[];stopped=torch.zeros_like(x,dtype=torch.bool)
        for t in range(8):
            seq.append(x)
            for e in eos:stopped|=x==e
            if t==7 or bool(stopped.all()):break
            h,ck=self.step(x[:,None],ck,self.query_mask)
            x=self.score(h).argmax(-1)
        seq=torch.stack(seq,1).cpu().tolist()
        scores,other,oi,gaps=[v.reshape(self.B,4,-1).cpu().tolist()for v in (codes,other,oi,large[:,0]-large[:,1])]
        tok=self.m.proc.tokenizer
        preds=[]
        for b in range(self.B):
            raw=seq[4*b:4*b+4]
            stop=[next((j for j,v in enumerate(l)if v in eos),None) for l in raw]
            answers=[tok.decode(l[:i],skip_special_tokens=False,clean_up_tokenization_spaces=False)for l,i in zip(raw,stop)]
            preds.append(dict(answers=answers,stopped=[i is not None for i in stop],
                tokens=[l if i is None else l[:i+1]for l,i in zip(raw,stop)],
                first_id=[l[0]for l in raw],first=[tok.decode(l[:1],skip_special_tokens=False)for l in raw],
                scores=scores[b],outside=[p[0]for p in other[b]],outside_id=[p[0]for p in oi[b]],gap=[p[0]for p in gaps[b]]))
        return preds
