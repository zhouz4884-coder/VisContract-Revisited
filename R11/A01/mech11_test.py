"""CPU single-row synthetic controls, no source images, samples or labels."""
import torch,json
from torch import nn
from torch.nn.functional import scaled_dot_product_attention
from types import SimpleNamespace as O
import mech11 as X
import mech11_fork as fork
import qq10 as q

torch.set_num_threads(1);torch.manual_seed(6122911)
def plain(mod,x,y,z,mask,**kw):
    h=x.size(1)//y.size(1)
    k=y.repeat_interleave(h,1);v=z.repeat_interleave(h,1)
    value=scaled_dot_product_attention(x,k,v,mask,scale=kw['scaling']).transpose(1,2).contiguous()
    if x.size(2)==1 and mask is not None and x.size(1)==28:
        value=value+(0.04*torch.ones_like(value))
    return value,None

class Cache:
    def __init__(self):self.layers={}
    def update(self,k,v,i):self.layers[i]=(k,v)
    def get_seq_length(self):return self.layers[0][0].size(2)

class Block(nn.Module):
    def __init__(self,i):
        super().__init__()
        self.self_attn=nn.Module();self.self_attn.o_proj=nn.Identity()
        self.self_attn.layer_idx=i
    def forward(self,z):return z

class LM(nn.Module):
    def __init__(self,m):
        super().__init__();self.m=m;self.layers=nn.ModuleList([Block(j)for j in range(28)])
    def forward(self,input_ids,position_ids,attention_mask,past_key_values,**kw):
        cache=past_key_values
        x=input_ids.float()
        assert torch.equal(position_ids[0],position_ids[2])
        y=(x[:,:,None]*.02+position_ids[0,:,:,None]*.015+torch.arange(q.D)[None,None,:]*.03).to(q.DT)
        n=x.size(1)
        for i,block in enumerate(self.layers):
            Q=(y[:,None].float()+torch.arange(q.QH)[None,:,None,None]/16).cos().to(q.DT)
            K=Q[:,::7].contiguous();V=Q[:,::7].roll(1,1).contiguous()
            if i in cache.layers:
                a,b=cache.layers[i]
                K,V=torch.cat((a,K),2),torch.cat((b,V),2)
            cache.update(K,V,i)
            mask=None
            if attention_mask is not None and n>1:
                assert attention_mask.size(-1)==K.size(2)
                mask=torch.zeros((1,1,n,K.size(2)),dtype=q.DT)
                mask[:,:,:,-n:]+=torch.full((n,n),-torch.inf,dtype=q.DT).triu_(1)
            z,_=self.m.attention['sdpa'](block.self_attn,Q,K,V,mask,scaling=q.D**-.5,is_causal=False)
            y=block(y*.92+.07*block.self_attn.o_proj(z.mean(2)))
        y[:,:,-1]=1 if n==1 else 0
        return O(last_hidden_state=y,past_key_values=cache)

def qmock():
    def head(x):
        h=x[:,:,:17].clone()
        h[:,:,0]=x[:,:,-1]*100-10
        return h
    m=O(tag='Q',device=torch.device('cpu'),native_op=plain,attention={'sdpa':plain},
       ends=[0],rule=q.rule(8192),tr=O(DynamicCache=Cache),net=O(lm_head=head),tt=O(decode=lambda x,skip_special_tokens:str(x)))
    m.lm=LM(m)
    m.answer=lambda seq:q.answer(m,seq)
    p=q.from_archive(m,3,16,-12)
    p.full=[tuple(torch.randn(1,4,19,128,dtype=q.DT)for _ in range(2))for i in range(28)]
    alt=[(torch.cat([k[:,:,:3],(k[:,:,3:]*1.35).bfloat16()],2),v)for k,v in p.full]
    p.seq=lambda turn,a=None:[6,7,9,int(a[1]),8] if turn else [6,7,9]
    p.histories=lambda:[p.seq(0),p.seq(1,'[4]')]
    return p,dict(ls=(p.start,p.full),ip=(p.start,alt))

def sample():
    p,t=qmock()
    data=X.run_page(p,dict.fromkeys(('12','21'),t),audit=True)
    a=data['layouts']['12']
    assert a==data['layouts']['21']and a['diagnostics']['local_ok']
    for b in '01':
        for k in ('nshift','residual'):
            aa=a['answers'][k+b*2];bb=a['answers']['native'+b]
            assert aa['sequence']==bb['sequence']
            assert all(z['common_max']==0 for z in a['compare']['native'+b+'__'+k+b*2].values())
        assert a['compare']['native'+b+'__rawshift'+b*2]['first']['common_max']>0
    for v in a['answers'].values():
        assert v['first']['eos']and v['own']['eos']and v['kl'][0]>=-1.e-7
    assert json.loads(json.dumps(data,allow_nan=False))['rope_delta']==-12
    paths={}
    for typ in ['injected','cached']:
        for mask in ['none','zero']:
            paths[typ,mask]=fork.trajectory(p.model,p,p.full,p.seq(0),typ,mask)[0]
        assert paths[typ,'none']!=paths[typ,'zero']
    assert paths['injected','none']==paths['cached','none']
    assert paths['injected','zero']==paths['cached','zero']
    assert paths['cached','none']==fork.trajectory(p.model,p,p.full,p.seq(0),'cached','raw')[0]
    print('Q 28 real-shape synthetic control passed',a['diagnostics']['maxima'])

def gemma():
    import aa10_test as t
    old=X.base._replay
    X.base._replay=lambda p,pk:t.Replay(p.model,pk)
    try:
        for tag in 'BENM':
            p,row=t.page(tag)
            data=X.run_page(p,dict.fromkeys(('12','21'),row),audit=True,orig=plain)
            a=data['layouts']['21']
            assert a['diagnostics']['local_ok']and data['S']==1
            assert len(a['diagnostics']['projection_trace']['support']['first'])==p.model.L
            assert json.loads(json.dumps(a,allow_nan=False))['readers']==p.model.rule['full']
            print(tag,'synthetic controls passed',a['diagnostics']['maxima']['ratio'])
    finally:X.base._replay=old

if __name__=='__main__':
    sample();gemma()
