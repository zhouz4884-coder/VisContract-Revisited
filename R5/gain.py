"""Two global decoder coefficients per model. Use calibration only, then a standalone packed-file read.
The score path always holds only one compressed visual prefix. All read branches are diagnostics."""
from pathlib import Path
import torch,time,sys,json,math,os
import physical3 as pp,posterior,scan,rules,two_fit
from physical3 import ad,t,b,fmt,sha,write
DT=b.DT
corners={'raw':(0.,0.),'hi':(1.,0.),'lo':(0.,1.),'both':(1.,1.)}
def delta(c):
    n=c.size(1)
    p=torch.nn.functional.pad(c,(0,0,0,(-n)%128),value=255).view(c.size(0),-1,128,c.size(-1))
    def adj(ix):
        mark=p==ix;freq=mark.sum(2,keepdim=True).float()
        return mark*(1-1/freq.clamp_min(1))
    return (.25*(adj(0)-adj(3))).reshape(c.size(0),-1,c.size(-1))[:,:n]
def decode(c,a,s,eta,dim,naive):
    d=delta(c);f=c.float()
    y=[]
    for name,strength in eta.items():
        if name==naive:inc=.25*(c==0)-.25*(c==3)
        else:inc=d*strength[dim]
        y.append((a+s*(f+inc)).to(DT))
    return torch.stack(y)
class Cal(scan.Ctrl):
    def __init__(self,net,u,schedule,theta):
        self.low=schedule;self.eta={**corners,'gain':theta,'repeat':(0.,0.)}
        super().__init__(net,u,[('bf',0)]+[(k,rules.code(schedule))for k in self.eta])
    def state(self,l,group,side,text):
        x=super().state(l,group,side,text)
        if side:return x
        s=self.u['s'];e=self.u['e'];raw=self.u['cache'][l][0][0,:,s:e]
        slim=group in self.low
        if slim:raw=raw.index_select(1,self.u['ord'])
        c,a,t=posterior.codes(raw)
        values=decode(c,a,t,self.eta,int(slim),None)
        n=raw.size(1)
        if self.u['qa_check']:assert torch.equal(x[1,:,s:s+n],values[0]) and torch.equal(posterior.count_mean(c,a,t),values[3])
        x[1:,:,s:s+n]=values
        return x
def run(net,proc,chosen,theta):
    costs=[];saved=[];images=[]
    for r in ad.iterate('cal',0,12):
        u=scan.pre(net,proc,r,4,False);u['qa_check']=r['idx']==0
        steps=len(u['ctl']['teacher']);ctl=Cal(net,u,chosen,theta)
        z=ad.forward(net,u['pos'],u['inputs'],ctl,len(ctl.names),steps)
        assert torch.equal(z[1],z[-1])
        lp=z.log_softmax(-1);p=lp[0].exp()
        kl=(p*(lp[0]-lp)).sum(-1).mean(-1)
        costs.append(kl[1:-1].tolist());images.append(r['src'])
        saved.append((z[1].cpu(),torch.stack([z[2]-z[1],z[3]-z[1]],-1).cpu(),p.cpu(),torch.ones(steps)/steps))
        del ctl,u,z
    return costs,saved,images
@torch.inference_mode()
def fit(dest,model,cal):
    f=Path(dest);f.mkdir(exist_ok=False);net,proc=ad.load(model)
    cfg=Path(cal)/'choice.json';w=rules.allocation(json.loads(cfg.read_bytes()));chosen=w['policies']['weighted']
    start=time.time()
    before,data,imgs=run(net,proc,chosen,[0.,0.])
    print('first pass',round(time.time()-start,1),flush=True)
    arrays=[torch.cat(x,0).cuda()for x in zip(*data)]
    theta,log=two_fit.solve(*arrays)
    del arrays
    after,final,src=run(net,proc,chosen,theta);assert imgs==src
    first=torch.tensor(before);mat=torch.tensor(after)
    assert torch.equal(first[:,:4],mat[:,:4])
    assert torch.equal(first[:,0],first[:,-1])
    assert all(torch.equal(a,b) for arr1,arr2 in zip(data,final)for a,b in zip(arr1,arr2))
    d={**corners,'gain':tuple(theta)}
    risk=dict(zip(d,mat.mean(0).tolist()))
    decision=min(d,key=risk.get);fixed=min(corners,key=risk.get)
    write(f/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),choice=sha(cfg),solver=sha(two_fit.__file__),post=sha(posterior.__file__),
          schedule=w,calibration=imgs,fit=log,theta=theta,parameters=d,mean=risk,selected=decision,corner=fixed))
    for i,src in enumerate(imgs):write(f/f'i{i:04d}.json',dict(src=src,kl=after[i]))
    print('selected',theta,decision,risk,flush=True)
    print('completed',len(imgs))
class Reader:
    def __init__(self,page,eta):self.page=page;self.eta=eta;self.ms={}
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;p=self.page
        kc,km,vc,vm=p.vals[i];s=p.s;n=p.ns[i];L=q.size(2);B=q.size(0)
        c=b.unpack_codes(kc,2);a,r=km.index_select(1,torch.arange(n,device='cuda')//128).float().unbind(-1)
        x=decode(c,a,r,self.eta,int(n!=p.n),'naive')
        y=b.expand(vc,vm,2,128,False).unsqueeze(0).expand(B,-1,-1,-1)
        def add(rows,live,side):
            z=p.prefix[i,side].unsqueeze(0).expand(B,-1,-1,-1)
            return torch.cat([z[:,:,:s],rows,z[:,:,s:],live],2)
        K=add(x,k,0);V=add(y,v,1)
        code=(n,L,K.size(2))
        if code not in self.ms:
            m=t.mk_mask(B,L,K.size(2),[])
            if n<p.n:m[:,:,:,s:s+n]=math.log(p.n/n)
            self.ms[code]=m
        return t.ORIG(mod,q,K,V,self.ms[code],**kw)
def reply(net,proc,page,eta,tokens):
    B=len(eta);x=torch.tensor([tokens],device='cuda').expand(B,-1)
    eos=torch.tensor(net.stop_r5,device='cuda');done=torch.zeros(B,dtype=torch.bool,device='cuda')
    prev=t.DynamicCache();seq=[];off=page.pos
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=Reader(page,eta)
    try:
        for j in range(24):
            pp0=ad.position(net,off,x.size(1),B)
            out=net.model.language_model(input_ids=x,position_ids=pp0,use_cache=True,past_key_values=prev,return_dict=True)
            off+=x.size(1);z=net.lm_head(out.last_hidden_state[:,-1,:]).float()
            if j==0:assert torch.equal(z[0],z[-1])
            x=z.argmax(-1,keepdim=True);seq.append(x[:,0])
            done|=(x==eos[None,:]).any(-1)
            if done.all():break
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
    answers={}
    for k,ids in zip(eta,torch.stack(seq,1).tolist()):
        limit=next((i for i,tok in enumerate(ids) if tok in net.stop_r5),len(ids))
        answers[k]=dict(ids=ids[:limit],eos=limit<len(ids),text=proc.tokenizer.decode(ids[:limit],skip_special_tokens=True).strip())
    assert answers['raw']==answers['repeat']
    return answers
@torch.inference_mode()
def read(dest,model,source,cal):
    d=Path(dest);d.mkdir(exist_ok=False);w=Path(source);file=w/'env.json';cf=Path(cal)/'env.json'
    old=json.loads(file.read_bytes());params=json.loads(cf.read_bytes())
    assert params['script']==sha(__file__) and params['schedule']==old['layout'] and params['choice']==old['choice']
    eta={**params['parameters'],'naive':[0.,0.],'repeat':[0.,0.]}
    assert old['script']==sha(pp.__file__) and old['fmt']==sha(fmt.__file__)
    net,proc=ad.load(model)
    for name in ('vision_tower','visual','multi_modal_projector'):
        if hasattr(net.model,name):delattr(net.model,name)
        assert not hasattr(net.model,name)
    torch.cuda.empty_cache()
    me=ad.identity(net)
    for k in ('adapter','engine','codec','revision','weights','cfg','name'):assert me[k]==old[k]==params[k]
    write(d/'env.json',dict(**me,argv=sys.argv,script=sha(__file__),source=sha(file),coeff=sha(cf),eta=eta,chosen=params['selected'],
          corner=params['corner'],visual_removed=True,arm='weighted',prefix=sha(pp.__file__)))
    st=time.time();pages=sorted(w.glob('p*/page.json'));assert len(pages)==168
    for j,path in enumerate(pages):
        z=json.loads(path.read_bytes());entry=z['cost']['weighted'];key=entry.get('alias','weighted')
        f=path.parent/(key+'.bin')
        assert sha(f)==entry['sha']
        p=fmt.File(f)
        assert p.length==entry['bytes'] and list(p.ns)==entry['counts'] and p.n==z['N'] and p.pos==z['pos']
        assert z['src'] not in params['calibration']
        rows=[]
        for q in z['questions']:
            assert set(q)=={'qid','tokens'}
            out=reply(net,proc,p,eta,q['tokens'])
            if j==0:assert out==reply(net,proc,p,eta,q['tokens'])
            rows.append(dict(qid=q['qid'],out=out))
        write(d/f'i{j:04d}.json',dict(src=z['src'],index=z['ordinal'],set=z['tag'],N=z['N'],file=entry['sha'],bytes=p.length,layout=key,rows=rows,duplicate=True))
        del p
        print(j+1,z['tag'],round(time.time()-st,2),flush=True)
    print('completed',len(pages))
if __name__=='__main__':
    if sys.argv[1]=='fit':fit(*sys.argv[2:])
    elif sys.argv[1]=='read':read(*sys.argv[2:])