"""Replay with real decoded history (not reference answers). Right-aligned suffixes receive their native logical positions."""
from types import SimpleNamespace
import torch
import engine4 as e
from engine4 import Read,ORIG
class Replay(Read):
    def __init__(self,m,tables,bias,start):
        self.tables=tables;self.bias=bias;self.start=start
        super().__init__(SimpleNamespace(model=m,start=start),[[]for _ in range(tables[0][0].size(0))])
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        assert i==len(self.seen)and self.history+q.size(2)==k.size(2)
        self.seen.append(i);owner=self.p.model.rule['owner'][i]
        a,b=self.tables[owner];Mkey=self.bias[owner]
        K=torch.cat((a,k),2);V=torch.cat((b,v),2);n=q.size(2)
        mask=torch.zeros(q.size(0),1,n,K.size(2),device=q.device,dtype=q.dtype)
        mask[:,:,:,:a.size(2)]=Mkey[:,None,None,:]
        mask[:,:,:,a.size(2):a.size(2)+self.maxlen]=self.padmask[:,None,None,:]
        if n>1:mask[:,:,:,-n:]+=torch.full((n,n),-torch.inf,dtype=q.dtype,device=q.device).triu_(1)
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,mask,is_causal=False,**kw)
    def forward(self,tokens,cache=None,history=0,last=1):
        self.history=history;self.seen=[];m=self.p.model
        positions=(torch.arange(tokens.size(1),device='cuda')[None,:]+history-self.padding[:,None]).clamp_min(0)+self.start
        if cache is None:cache=e.tr.DynamicCache(config=m.net.config.text_config)
        e.functions['sdpa']=self
        try:out=m.net(input_ids=tokens,position_ids=positions,past_key_values=cache,use_cache=True,return_dict=True,logits_to_keep=last)
        finally:e.functions['sdpa']=e.SDPA
        assert len(self.seen)==m.L
        return out.logits[:,-last:].float(),out.past_key_values
    def answer_rows(self,suffixes):
        assert len(suffixes)==len(self.arms) and all(suffixes)
        L=max(map(len,suffixes));self.maxlen=L
        assert self.start+L+24<self.p.model.rule['window']
        self.padding=torch.tensor([L-len(x)for x in suffixes],device='cuda')
        self.padmask=torch.zeros(len(suffixes),L,device='cuda',dtype=e.DT)
        self.padmask.masked_fill_(torch.arange(L,device='cuda')[None,:]<self.padding[:,None],-torch.inf)
        self.p.suffix=torch.tensor([[2]*(L-len(x))+x for x in suffixes],device='cuda')
        return self.generate()
def from_mask(p,arms):
    # Each list entry: (prefix blocks, [source masks over complete prefix]); tensors stay on the GPU.
    nsrc=len(p.model.rule['price'])
    tables=[];bias=[]
    for i in range(nsrc):
        tables.append(tuple(torch.cat([a[0][i][t]for a in arms],0)for t in (0,1)))
        bias.append(torch.stack([a[1][i]for a in arms]))
    return Replay(p.model,tables,bias,p.start)
def neutral(p):return [torch.zeros(p.end,dtype=e.DT,device='cuda')for _ in p.model.rule['price']]
def compressed(p,order,rows):
    bias=neutral(p)
    for i,k in enumerate(rows):
        if k==p.n:continue
        bias[i][p.idx]=-torch.inf
        bias[i][p.idx[order[:k]]]=0.
    return p.blocks,bias
def quantized(p,plan,memo):
    import quant
    s=int(p.idx[0]);assert s+p.n==p.end
    out=[]
    for i,z in enumerate(plan):
        pair=[]
        for side,(x,b)in enumerate(zip(p.blocks[i],z)):
            if (i,side,b)not in memo:
                state=quant.prepare(x[:,:,s:],i,side)
                decoded=quant.encode(state,i,side,b)
                memo[i,side,b]=torch.cat((x[:,:,:s],decoded),2)
            pair.append(memo[i,side,b])
        out.append(tuple(pair))
    return out,neutral(p)