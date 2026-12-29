"""Local synthetic CPU tests for aa10. No data files, no model or package downloads."""
import sys,json,torch
from types import SimpleNamespace as NS
from torch import nn
import torch.nn.functional as F
import aa10
import aa10_ops as op


def math_checks():
    for h in (1,2):
        for t in (1,4,33,65):
            b=12;s=4;n=17;d=8;H=8;T=t+5
            q=torch.randn(b,H,t,d,dtype=torch.double)
            k,x,v=[torch.randn(b,h,s+n+T,d,dtype=torch.double)for _ in range(3)]
            x[:,:,:s]=k[:,:,:s];x[:,:,s+n:]=k[:,:,s+n:]
            pad=torch.zeros(b,T,dtype=q.dtype)
            pad[2,:2]=-torch.inf
            mask=F.pad(op.combine_mask(b,t,T,pad,'cpu',q.dtype),(s+n,0))
            mask[3,:,:,s:s+n:3]=-torch.inf
            mask[4,:,:,s:s+n]=-torch.inf
            mask[5,:,:,:s]=-torch.inf;mask[5,:,:,s+n:]=-torch.inf
            for m in (mask,torch.isfinite(mask)):
                for cap in (None,3.0):
                    ref=op.reference(q,k,x,v,m,s,s+n,.71,cap)
                    for dtype in (torch.float64,torch.float32):
                        direct,split,shift,_=op.four(q,k,x,v,m,s,s+n,.71,cap,dtype=dtype)
                        a,r=(1e-9,1e-9)if dtype==torch.float64 else(op.ATOL,op.RTOL)
                        for y in [split,shift]:
                            torch.testing.assert_close(ref,y.double(),rtol=r,atol=a)
                    baseline=op.reference(q,k,k,v,m,s,s+n,.71,cap)
                    torch.testing.assert_close(baseline,direct.double(),rtol=op.RTOL,atol=op.ATOL)
    print('Independent FP64 and FP32 direct, split and logit shift passed. HS=1/2, additive/bool, empty partitions, softcap and 32n+1.')


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn=nn.Module()
        self.self_attn.o_proj=nn.Identity()
    def forward(self,x):return x


def page(tag):
    cfg={'B':(35,5,14,1),'E':(42,6,23,2),'N':(30,5,19,2),'M':(35,5,19,2)}
    L,period,last,h=cfg[tag]
    G=list(range(period-1,last+1,period))
    owner=[i if i<=last else last if (i+1)%period==0 else last-1 for i in range(L)]
    layers=nn.ModuleList(Block()for _ in range(L))
    lm=nn.Module();lm.layers=layers
    m=NS(tag=tag,lm=lm,net=nn.Identity(),L=L,ends=[3,4],
         rule=dict(n=L,full=list(range(period-1,L,period)),sources={'global':G},owner=owner,window=512,
                   heads=h,price=[4*h*8]*(last+1)),layers={id(u.self_attn):i for i,u in enumerate(layers)})
    class Page:
        model=m;s=2;N=11;start=13
        full=[tuple(torch.randn(1,h,13,8).bfloat16()for j in range(2))for i in range(last+1)]
        def seq(self,t,ans):
            return [8,9,7]+[int(c)for c in str(ans)]+[8]
        def histories(self):return [9,7,6],self.seq(1,'113')
    p=Page()
    def answer(v):
        n=next((j for j,a in enumerate(v)if a in m.ends),len(v))
        return dict(ids=v[:n],text=str(v[0]),eos=n<len(v))
    m.answer=answer
    kv=[(a.clone(),b.clone())for a,b in p.full]
    alt=[(a.clone(),b.clone())for a,b in p.full]
    for i in G:alt[i][0][:,:,p.s:]*=1.33
    return p,dict(ls=(p.start,kv),ip=(p.start,alt))


class Replay:
    def __init__(self,m,pk):
        self.m=m;self.arms=list(range(len(pk)))
        self.tables=[tuple(torch.cat([v[1][i][j]for v in pk])for j in (0,1))
                     for i in range(len(m.rule['price']))]
        self.bias=[torch.zeros(len(pk),pk[0][0])for t in self.tables]
        self.start=pk[0][0]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.m.layers[id(mod)];owner=self.m.rule['owner'][i]
        pk,pv=self.tables[owner]
        a,b=torch.cat((pk,k),2),torch.cat((pv,v),2)
        mask=F.pad(op.combine_mask(q.size(0),q.size(2),k.size(2),self.padmask,q.device,q.dtype),(self.start,0))
        H=q.size(1)//k.size(1)
        z=F.scaled_dot_product_attention(q,a.repeat_interleave(H,1),b.repeat_interleave(H,1),mask,scale=kw['scaling'])
        return z.transpose(1,2).contiguous(),None
    def forward(self,x,past,history):
        m=self.m
        self.history=history;cache={}if past is None else past
        batch,T=x.shape
        state=torch.sin(x.float()[:,:,None]*torch.arange(32)[None,None,:]*.051).bfloat16()
        for i,block in enumerate(m.lm.layers):
            j=m.rule['owner'][i]
            q=state.reshape(batch,T,4,8).transpose(1,2).contiguous()
            if i==j:
                h=m.rule['heads']
                k,v=q[:,:h],q[:,h:2*h]
                if j in cache:k,v=[torch.cat([a,b],2)for a,b in zip(cache[j],(k,v))]
                cache[j]=(k,v)
            k,v=cache[j]
            y,_=self(block.self_attn,q,k,v,scaling=.13,dropout=0.)
            state=block(state+block.self_attn.o_proj(y.reshape(batch,T,32))*0.08)
        z=state[:,-1:].float()
        if history>=4:z[:,:,3]=100.
        return z,cache


def full_check():
    aa10._replay=lambda p,pk:Replay(p.model,pk)
    for tag in 'BENM':
        p,row=page(tag)
        for old in (True,False):
            o=aa10.run_page(p,{'J':row},scope='private'if old else 'all',legacy=old,audit=True)
            assert o['layouts']['J']['diagnostics']['local_ok']
            assert o['layouts']['J']['diagnostics']['trace']
            assert o['layouts']['J']['nohook']['native0']['first_ids']
            assert bool(o.get('legacy'))==old
            assert json.loads(json.dumps(o,allow_nan=False))['scope']==o['scope']
        probe=aa10.run_page(p,{'J':row,'F':row},probe=True,audit=False)
        assert probe['layouts']['J']==probe['layouts']['F']
        assert probe['layouts']['F']['answers']['split01']['own']is None
        # The check rejects a changed V and an unauthorized local K edit.
        for j in (0,1):
            row['ip'][1][0][j][0,0,4,2]+=1.
            try:aa10._ok(p,row['ls'],row['ip'],'all')
            except AssertionError:pass
            else:raise AssertionError("modified local source was accepted")
            row['ip'][1][0][j].copy_(row['ls'][1][0][j])
        print(tag,'legacy and new, first / fixed / own, hooks, dual layouts and negative controls passed')


if __name__=='__main__':
    torch.manual_seed(6122811)
    torch.set_num_threads(1)
    math_checks()
    full_check()

