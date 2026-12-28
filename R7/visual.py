"""Unknown-query visual rank orders and allocation crossover on native BF16 rows."""
import os,sys,json,math,time,hashlib
from pathlib import Path
import numpy as np,torch
import engine4 as e, position_plan as plan
from engine4 import Model,Read,info,write,ORIG,digest,key_id
def origin(key):
    return Path('../R6/Price'+('Fix' if key=='B' else '')+key+'/env.json')
def capture(m,image,src,style):
    # No question or answer in scope. Fixed formatting is removed after the last image position.
    r=dict(image=image,source=src,style=style,prompt='')
    vals,idx,cut=m.prepare(r);tmp=[]
    def fetch(mod,a,kw):
        x=kw['inputs_embeds']
        tmp.append(x[0].index_select(0,idx).float().contiguous())
    h=m.lm.register_forward_pre_hook(fetch,with_kwargs=True)
    try:p=m.capture(r)
    finally:h.remove()
    assert len(tmp)==1 and tmp[0].size(0)==p.n and p.end==cut and torch.equal(idx,p.idx)
    p.check();return p,tmp[0],vals
def bind(m,p,vals,r):
    q,idx,end=m.prepare(r)
    assert end==p.end and torch.equal(p.idx,idx)
    assert torch.equal(q['input_ids'][:,:end],vals['input_ids'][:,:end])
    for k in ['pixel_values','image_position_ids','token_type_ids']:
        if k in q:
            assert torch.equal(q[k] if k!='token_type_ids'else q[k][:,:end],vals[k]if k!='token_type_ids'else vals[k][:,:end])
    p.suffix=q['input_ids'][:,end:]
    p.length=q['input_ids'].size(1)
    assert p.suffix.size(1)<65
    return q
def orders(p,emb,full=True):
    r=plan.rank(emb.cpu().numpy())
    n=p.n
    if full:
        energies=[]
        for k,v in p.blocks:
            z=v[0].index_select(1,p.idx).float()
            norms=z.square().sum(-1);nu=norms.mean(1,keepdim=True).clamp_min(1.e-24)
            energies.append((norms/nu).mean(0))
        w=torch.stack(energies).mean(0).cpu().numpy().astype(float)
        r['energy']=np.argsort(-w,kind='stable').tolist()
        g=(w>0)&(w>=np.quantile(w,.1))
        f=(z/nu.sqrt().unsqueeze(2)).transpose(0,1).reshape(n,-1).cpu().numpy()
        f=f*np.sqrt(w*g)[:,None]
        f/=max(1e-12,float(np.sqrt((f[g]**2).sum(1).mean())))
        valid=plan.logdet(f@f.T,valid=g)
        assert len(valid)>=p.m
        r['tail']=valid+[int(i)for i in np.flatnonzero(~g)]
        r['rand']=np.random.default_rng(key_id(p.src,0)).permutation(n).tolist()
        r['grid']=np.floor((np.arange(p.m)+.5)*n/p.m).astype(int).tolist()
    for k,a in r.items():
        if k=='grid':assert len(a)==len(set(a))==p.m
        else:assert sorted(a)==list(range(n))
    return r
def pairlayout(v,N,m):
    p=v['price'];g=v['sources']['global'];adj=v['sources']['equal_cost']
    swap=g[:-1]+adj[-(p[g[-1]]//min(p)):]
    a={k:[N if i in keep else m for i in range(len(p))]for k,keep in [('intact',g),('swap',swap)]}
    assert np.dot(p,a['intact'])==np.dot(p,a['swap'])
    return a
def policies(v,meas,N,m):
    z,b=plan.layouts(v,meas,N);z.update(pairlayout(v,N,m))
    z['full']=[N]*len(v['price']);opts={'full':('div','full',0)}
    for kind in ('rand','grid','energy','tail','div','det'):
        for f in ('intact','swap'):opts[kind+'_'+f]=(kind,f,1)
    for kind in ('div','det'):
        for f in ('flat','equal','last','prev','back','cal'):opts[kind+'_'+f]=(kind,f,0)
        for f in ('flat','equal','last'):opts[kind+'_'+f+'_log']=(kind,f,1)
    for f in ('flat','equal','last','cal'):opts['ind_'+f]=('ind',f,1)
    opts['duplicate']=opts['div_last']
    return z,opts
def chosen(src,N,i,kind,orders,k):
    if k==N:return np.arange(N)
    if kind=='ind':return np.random.default_rng(key_id(src,i+11)).permutation(N)[:k]
    return np.array(orders[kind][:k],dtype=int)
class Mask(Read):
    def __init__(self,p,z,opts,orders):
        super().__init__(p,[[]for _ in opts])
        v=p.model.rule;self.bias=[]
        for i in range(len(v['price'])):
            b=np.zeros((len(opts),p.n),dtype=np.float32)
            for j,(kind,f,log)in enumerate(opts.values()):
                k=z[f][i]
                if k==p.n:continue
                ix=chosen(p.src,p.n,i,kind,orders,k)
                b[j].fill(-np.inf);b[j,ix]=math.log(p.n/k)if log else 0.
                assert len(ix)==k and np.isfinite(b[j]).sum()==k
            self.bias.append(torch.tensor(b,dtype=e.DT,device='cuda'))
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        p=self.p;batch,H,n,D=q.shape
        assert i==len(self.seen)and k.size(2)==self.history+n
        self.seen.append(i);pk,pv=p.blocks[i]
        K=torch.cat((pk.expand(batch,-1,-1,-1),k),2);V=torch.cat((pv.expand(batch,-1,-1,-1),v),2)
        M=torch.zeros((batch,1,n,K.size(2)),dtype=q.dtype,device='cuda')
        if n>1:M[:,:,:, -n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)
        M[:,:,:,p.idx]=self.bias[p.model.rule['owner'][i]][:,None,None,:]
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,M,is_causal=False,**kw)
def environment(m):
    return dict(**m.env,script=digest(__file__),algorithm=digest(plan.__file__),solver=digest('tight_plan.py'),protocol=digest('选位预案.md'),origin=digest(origin(m.tag)),argv=sys.argv)
@torch.inference_mode()
def run(job,key):
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key)
    ref=json.loads(origin(key).read_bytes());v=m.rule;assert ref['prior']==v
    write(d/'env.json',environment(m));j=0;st=time.time()
    for task in ['doc','chart']:
        for r in e.iterate(task,0,96):
            p,emb,blank=capture(m,r['image'],r['source'],r['style'])
            ordering=orders(p,emb);z,opts=policies(v,ref['policy']['measures'],p.n,p.m)
            ctl=Mask(p,z,opts,ordering)
            q=bind(m,p,blank,r)
            scores,ans=ctl.generate();a=list(opts).index('div_last')
            assert torch.equal(scores[a],scores[-1])and ans[a]==ans[-1]
            if j%96==0:
                zz,yy=ctl.generate();assert torch.equal(zz,scores)and yy==ans
            native=m.native(q) if j%12==0 else None
            row=dict(src=p.src,task=task,qid=r['qid'],index=r['ix'],inputs=info(p),rows=z,opts=opts,ordering=ordering,
               answers=dict(zip(opts,ans)),native=native,dup=True,features=list(emb.shape))
            write(d/f'i{j:04d}.json',row);j+=1
            print(j,task,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',j)
if __name__=='__main__':run(*sys.argv[1:])