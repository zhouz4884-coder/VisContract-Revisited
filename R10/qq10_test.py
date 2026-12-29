"""Non-model CPU controls. No checkpoint, data, output or external directory access."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
os.environ['CUDA_VISIBLE_DEVICES']=''
import math,torch
from types import SimpleNamespace as NS
import qq10 as q
torch.manual_seed(10525);torch.set_num_threads(1)
H,D,Q,G=q.H,q.D,q.QH,q.GROUP

def reference(qs,a,b,val,tk,tv,mask,s,code,scale):
    # Explicit ungrouped direct denominator for each original query head.
    z=[]
    for head in range(Q):
        h=head//G;query=qs[head].double()*scale
        x=torch.cat((a[h,:s],tk[h]),0).double()
        text=query@x.T+torch.cat([mask[:,:s],mask[:,a.size(1):]],-1)
        image=[]
        for key in (a,b):
            image.append(query@key[h,s:].double().T+mask[:,s:a.size(1)])
        t,z0,z1=text,image[int(code[0])],image[int(code[1])]
        base=torch.maximum(t.amax(1,keepdim=True),z0.amax(1,keepdim=True))
        g=(z0-base).exp().sum(-1,keepdim=True);e=(t-base).exp()
        vt=torch.cat((val[h,:s],tv[h]),0).double()
        m=(z1-z1.amax(-1,keepdim=True)).exp()
        m=m/m.sum(1,keepdim=True)
        z.append((e@vt+g*(m@val[h,s:].double()))/(e.sum(1,keepdim=True)+g))
    return torch.stack(z,1)
def algebra():
    maxerr={torch.float32:0.,torch.float64:0.}
    for T,history in [(1,9),(4,0),(33,0),(65,0)]:
        L=T+history;n=17;s=4
        qs=torch.randn(Q,T,D)
        a,b,v=[torch.randn(H,n+s,D)for _ in range(3)]
        b[:,:s]=a[:,:s]
        tk,tv=torch.randn(2,H,L,D)
        mask=torch.zeros(T,n+s+L)
        mask[:,-T:]=torch.full((T,T),-torch.inf).triu_(1)
        mask[:,n+s:n+s+min(3,L-1)]=-torch.inf
        mask[:,s+3]=-torch.inf
        for code in ('00','10','01','11'):
            for dtype in (torch.float32,torch.float64):
                u=reference(qs,a,b,v,tk,tv,mask,s,code,D**-.5)
                for kind in (('dense','split','shift')if code[0]==code[1]else('split','shift')):
                    probe=[]
                    r=q.partition(qs,a,b,v,tk,tv,mask,s,D**-.5,code,kind,probe,dtype,7)
                    err=(r-u).abs().max().item();maxerr[dtype]=max(maxerr[dtype],err)
                    assert sum(sample[1]for sample in probe)==0 and torch.isfinite(r).all()
                    if dtype==torch.float64:torch.testing.assert_close(u,r,rtol=1.e-9,atol=1.e-9)
                    else:torch.testing.assert_close(u,r.double(),rtol=1.e-4,atol=1.e-5)
    return maxerr

class Cache:
    def __init__(self):self.layers={}
    def update(self,k,v,i):
        self.layers[i]=k,v
    def get_seq_length(self):
        return self.layers[0][0].size(2)
class LM:
    # Small interface stand-in. Synthetic Q varies with M-RoPE position, current token and hidden states.
    def __init__(self,m):self.m=m
    def __call__(self,input_ids,position_ids,use_cache,past_key_values,return_dict,attention_mask=None):
        assert torch.equal(position_ids[0],position_ids[1])and torch.equal(position_ids[1],position_ids[2])
        y=(torch.arange(D)[None,None,:]*.01+input_ids[:,:,None].float()*.05+position_ids[0,:,:,None]*.01).to(q.DT)
        for i in range(28):
            Q0=(y[:,None,:,:].float()+torch.arange(28)[None,:,None,None]/20+i/32).sin().to(q.DT)
            K=Q0[:,::7].contiguous();V=y[:,None].expand(-1,H,-1,-1).contiguous()
            if use_cache:
                if i in past_key_values.layers:
                    a,b=past_key_values.layers[i]
                    K=torch.cat([a,K],2);V=torch.cat([b,V],2)
                past_key_values.layers[i]=K,V
            mask=None
            if attention_mask is not None:
                n=input_ids.size(1)
                assert attention_mask.shape[-1]==K.size(2)
                mask=torch.zeros(1,1,n,K.size(2),dtype=q.DT)
                mask[:,:,:,-n:]=torch.full((n,n),-torch.inf,dtype=q.DT).triu_(1)
            z,_=self.m.attention['sdpa'](NS(layer_idx=i),Q0,K,V,mask,scaling=D**-.5,dropout=0.,sliding_window=None,is_causal=False)
            y=(.93*y+.05*z.mean(2)).to(q.DT)
        return NS(last_hidden_state=y,past_key_values=past_key_values)
def plain(mod,x,y,z,mask,**kw):
    assert not kw['is_causal']
    s=x.float()*kw['scaling']@y.repeat_interleave(G,1).float().transpose(-1,-2)+mask.float()
    return (s.softmax(-1)@z.repeat_interleave(G,1).float()).transpose(1,2).to(q.DT),None
def integration():
    W=torch.randn(D,128,dtype=q.DT)
    m=NS(attention={'sdpa':plain},native_op=plain,tr=NS(DynamicCache=Cache),rule=q.rule(8192),
         net=NS(lm_head=lambda x:x@W),tt=NS(decode=lambda ids,skip_special_tokens:str(ids)),ends=[140])
    m.lm=LM(m);p=q.from_archive(m,3,16,-12)
    p.blocks=[tuple(torch.randn(1,4,19,128,dtype=q.DT) for k in range(2))for _ in range(28)]
    p.full=p.blocks
    alt=[(torch.cat([k[:,:,:3],(k[:,:,3:]*1.35).bfloat16()],2),v)for k,v in p.blocks]
    x=[21,20,19,18,17,16,15];y=[31,26,18]
    z,r=q.watch(p,x,3)
    assert tuple(z.shape)==(3,128)and len(r)==28
    assert r[0][0].shape==(1,28,len(x),128)and r[0][1].shape==(1,4,len(x),128)
    assert torch.equal(z,q.Replay(p,[p.blocks]).forward(x,last=3)[0])
    j=q.Replay(p,[p.blocks,p.blocks,alt]).forward([x,y,x],last=2)
    assert torch.equal(j[0],z[-2:])
    assert torch.equal(j[1],q.Replay(p,[p.blocks]).forward(y,last=2)[0])
    runtime=q.Replay(p,[p.blocks,p.blocks]);a,t=runtime.answer_rows([x,y],limit=4)
    assert torch.equal(a[0],z[-1])and t[1]==q.Replay(p,[p.blocks]).answer_rows(y,limit=4)[1][0]
    runs={}
    for kernel in ('split','shift','dense'):
        codes=['00','11'] if kernel=='dense'else ['00','11','10','01']
        handle=q.Replay(p,[p.blocks]*len(codes),[alt]*len(codes),codes,kernel=kernel,audit=True,precision=torch.float64)
        logits,data=handle.answer_rows([x,y,x,y][:len(codes)],limit=3)
        assert handle.local_report()['violations']==0 and handle.local_report()['finite']
        runs[kernel]=(logits,data)
    a,t=runs['split']
    for k,(b,s) in runs.items():assert torch.equal(a[:len(s)],b)and t[:len(s)]==s
    assert m.attention['sdpa'] is plain
    import qq10_8 as extra
    m.device='cpu'
    for lim in (1,3):
        a1,y1,_,_=extra.no_hook(p,p.blocks,x,lim)
        a2,y2,_,_=extra.launch(p,p.blocks,alt,'sdpa00',x,lim)
        assert torch.equal(a1,a2)and y1==y2
    p.seq=lambda t,ans=None:x if not t else (y+[len(ans)%37])
    m.ends=list(range(128))
    p.histories=lambda:[x,p.seq(1,'[]')]
    common=[extra.launch(p,p.blocks,p.blocks,'sdpa00',w,1)[0] for w in p.histories()]
    result=extra.arm(p,p.blocks,alt,common,True)
    assert set(result['answers'])==set(extra.names())
    assert all(row['first_difference']==-1 for k,w in result['checks'].items() if k.startswith('sdpa_cache') for row in w)
    return dict(cell_reassembly='pass',observed=len(r),pad=4)

def codec():
    from pathlib import Path
    import sys
    here=Path(__file__).resolve().parent
    sys.path.append(str(here.parent/'R8'))
    import codec10 as c
    # No data access beyond the framework's explicit identity allowlist.
    r=q.rule(8192)
    model=NS(rule=r)
    n=79;s=15
    p=q.from_archive(model,s,n,-56)
    p.full=[tuple(torch.randn(1,H,n+s,D,dtype=q.DT)for _ in range(2))for _ in range(q.LAYERS)]
    shelf=c.Shelf(p)
    rt=c.rot(D,4,0,'cpu')
    re=float((rt@rt.T-torch.eye(D)).abs().max())
    assert re<1.e-6
    lengths={}
    for cap in [70,84]:
        plan=[[2 if i<cap-56 else 1,1] for i in range(28)]
        assert sum(map(sum,plan))==cap
        raw={};group={}
        for mode in ('LS','IP','CONST12'):
            buf,bill=shelf.encode(plan,mode)
            (start,bank),decoded,logical=c.blocks(buf,r,mode,'cpu')
            assert logical==p.start+p.delta and start==p.start and decoded==plan
            assert all(torch.equal(x,y)for pair,xs in zip(bank,shelf.layout(plan,mode)) for x,y in zip(pair,xs))
            raw[mode]=buf;group[mode]=bank
            assert len(buf)==4*(8+28+28*5)+28*(4*H*D*(s+1)+4*H*n)+n*D*H*cap//8
        assert raw['CONST12']==raw['LS'] and len(raw['LS'])==len(raw['IP'])
        assert all(torch.equal(l[1],i[1]) and torch.equal(l[0][:,:,:s],i[0][:,:,:s])
                   for l,i in zip(group['LS'],group['IP']))
        diff=0
        for j,(bit,_) in enumerate(plan):
            lhs=shelf.raw[j,0,bit,'LS'];rhs=shelf.raw[j,0,bit,'IP']
            a=2*H*D;b=a+2*n*H
            assert lhs[:a]==rhs[:a] and lhs[b:]==rhs[b:]
            diff+=lhs[a:b]!=rhs[a:b]
        assert diff==28
        lengths[cap]=len(raw['LS'])
    return dict(rotation_error=re,bytes=lengths)

if __name__=='__main__':
    print(algebra());print(integration());print(codec())

