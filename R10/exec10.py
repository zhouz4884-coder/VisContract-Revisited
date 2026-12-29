"""Shared time-aligned replay. All outputs are raw. No scoring routines."""
from base10 import *
from codec10 import *
import torch,engine4 as e,batch8 as bt,low_archive as ar
def get(m,j,cal=False):
    if m.tag=='Q':
        import qq10
        return qq10.calpage(m,j)if cal else qq10.base(m,j)
    return calpage(m,j)if cal else base(m,j)
def bind(p):
    if p.model.tag=='Q':
        import qq10
        qq10.enrich(p);return p
    return enrich(p)
def rows(p,packs):
    if p.model.tag=='Q':
        import qq10
        return qq10.Replay(p,[x[1]for x in packs])
    return ar.replay(p.model,packs)
def ready(c,x,last=1):
    if not isinstance(c,bt.Replay):return c.forward(x,last=last)
    n=len(c.arms);L=len(x)
    c.padding=torch.zeros(n,device='cuda',dtype=torch.long);c.maxlen=L
    c.padmask=torch.zeros((n,L),device='cuda',dtype=DT)
    return c.forward(torch.tensor([x]*n,device='cuda'),last=last)[0]
def loss(zf,z):
    a=zf.double().log_softmax(-1)
    return (a.exp()*(a-z.double().log_softmax(-1))).sum(-1)
def teacher(p):
    w=p.teacher()[0];toks=w['ids'][:4]
    if len(toks)<4 and w['eos']:toks=toks+[p.model.ends[0]]
    assert 1<=len(toks)<=4
    return p.seq(0)+toks[:-1],len(toks)
def watch(p,x,T=1,allread=False):
    if p.model.tag=='Q':
        import qq10
        return qq10.watch(p,x,T)
    class Cap(bt.Replay):
        def __call__(self,mod,q,k,v,attention_mask=None,**kw):
            y=super().__call__(mod,q,k,v,attention_mask,**kw)
            i=p.model.layers.get(id(mod))
            if i is not None and (allread or i in p.model.rule['full']):
                assert not kw.get('softcap')and not kw.get('dropout')and q.size(2)==k.size(2)==len(x)
                self.qkv[i]=(q.float()*kw['scaling'],k.detach(),v.detach())
            return y
    z=rows(p,[(p.start,p.full)]);z.__class__=Cap;z.qkv={}
    return ready(z,x,T)[0],z.qkv
def savecal(p,x,T,z,cap,d,j):
    f=Path(d)/f'c{j:02d}.pt'
    assert not f.exists()
    with f.open('xb')as o:torch.save(dict(src=p.src,s=p.s,N=p.N,x=x,T=T,z=z,cap=cap,delta=getattr(p,'delta',0),
        full=p.full,ans=p.teacher(),first=p.seq(0)),o)
    return digest(f)
def readcal(d,m,j):
    d=Path(d);f=d/f'c{j:02d}.pt';meta=rd(d/f'i{j:04d}.json');assert digest(f)==meta['tensor']
    a=torch.load(f,weights_only=True,map_location='cuda');p=Page()
    for k in ('s','N','full','delta','src'):setattr(p,k,a[k])
    p.start=p.s+p.N;p.model=m;p._first=a['first'];p._teacher=a['ans'];p.j=j;p.idx=j
    assert p.src==W['cal'][j]['src'] and p.src==meta['src']
    return p,a['x'],a['T'],a['z'],a['cap']
def group_fields(p,qkv,i,nlast=None):
    q,k,v=qkv
    h=k.size(1);g=q.size(1)//h;D=q.size(-1);L=q.size(2)
    a=L if nlast is None else nlast
    x=q[0,:,-a:].reshape(h,g*a,D).float()
    K,V=p.full[i]
    tx=torch.cat((K[:,:,:p.s],k),2)[0].float()
    tv=torch.cat((V[:,:,:p.s],v),2)[0].float()
    y=x@tx.transpose(-1,-2)
    y[...,p.s:]+=torch.full((a,L),-torch.inf,device=x.device).triu_(1+L-a).repeat(g,1)
    t=y.softmax(-1)@tv;T=y.logsumexp(-1)
    im=K[0,:,p.s:].float();z=x@im.transpose(-1,-2)
    prob=z.softmax(-1);m=prob@V[0,:,p.s:].float()
    A=z.logsumexp(-1);alpha=(A-T).sigmoid()
    return SimpleNamespace(q=x,g=g,h=h,L=a,d=D,T=T,t=t,A=A,z=z,m=m,alpha=alpha,K=im,V=V[0,:,p.s:].float(),prob=prob)
def pack_forward(m,sh,plans,folder):
    """Write each unique physical object once. Unchanged files carry multiple logical names."""
    out={};records={};stored={}
    for label,(v,mode,R)in plans.items():
        k=file_key(v,mode,sh.G,R)
        if k not in stored:
            pk,ref=store_one(sh,folder,v,mode,R)
            stored[k]=ref
        ref=stored[k];records[label]=dict(ref,rule=mode,source_ref=k)
    return records
def read_pk(m,sr,folder,memo=None):
    raw=(Path(folder)/(sr['sha']+'.bin')).read_bytes()
    assert len(raw)==sr['bytes'] and H(raw)==sr['sha']
    pk,plan,logical=blocks(raw,m.rule,sr['rule'],'cuda',memo)
    assert plan==sr['layout']
    return pk,logical
def location(p,pk,logical):
    assert p.start==pk[0]and p.start+getattr(p,'delta',0)==logical
def outrec(a,b,x,y,k1,k2):
    return dict(first=a,own=b,hist=[key(x),key(y)],length=[len(x),len(y)],kl=[float(k1),float(k2)])
def basic(p,packets,ctrl=None,full=True):
    names=list(packets);a,z=p.histories();items=list(packets.values());n=len(items)
    h=ctrl if ctrl is not None else rows(p,items)
    t=clock();x,y=h.answer_rows([a]*n)
    zt=ready(h,z)[:,0];t1=clock()
    more=[p.seq(1,b['text'])for b in y]
    _,b=h.answer_rows(more)
    d1=loss(x[:1],x);d2=loss(zt[:1],zt)
    answers={name:outrec(y[i],b[i],a,more[i],d1[i],d2[i])for i,name in enumerate(names)}
    return answers,dict(firstfix=t1-t,second=clock()-t1,maxlen=max(map(len,more)),batch=n)
