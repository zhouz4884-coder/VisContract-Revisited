"""New image-only row allocation evaluation. Compare all precommitted policies at the same ceiling.
Batched padding for paired diagnostic only. A separate file path is required for serving claims."""
from pathlib import Path
import time,math,hashlib,json,sys,zipfile,os,io
import numpy as np,torch
import physical3 as pp,adapters3 as ad,row_controls as rc,row_solver as solver
from adapters3 import a,b,t,sha,write,DT
from PIL import Image
class Mass:
    def __init__(self,cache,s,e,order):self.cache=cache;self.s=s;self.e=e;self.order=order;self.rows=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        K,V=self.cache[mod.layer_idx];K=torch.cat((K,k),2);V=torch.cat((V,v),2)
        h=K.size(1);l=q.size(2);w=min(4,l);d=q.size(-1);g=q.size(1)//h
        z=(q[0,:,-w:].float().reshape(h,g*w,d)@K[0].float().transpose(-1,-2))*kw['scaling']
        m=t.mk_mask(1,l,K.size(2),[])
        z=z+m[0,0,-w:].repeat(g,1)
        p=z.softmax(-1)[:,:,self.s:self.e]
        self.rows.append((p.sum(-1)-p.index_select(2,self.order).sum(-1)).mean())
        return t.ORIG(mod,q,K,V,m,**kw)
def calibrate(net,proc,cal):
    data=[json.loads(f.read_bytes()) for f in sorted(Path(cal).glob('i*.json'))]
    assert len(data)==12
    slope=rc.coefficient(data)
    mass=[]
    for r,old in zip(ad.iterate('cal',0,12),data):
        assert r['src']==old['image'] and r['qid']==old['qid']
        cache,s,e,pos,ts,native,vals=ad.make(net,proc,r)
        f,ok,_=a.feats(cache,s,e,torch.float32)
        ids=a.block(f,ok,[old['m']]).sort().values
        assert hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()==old['order']
        ctrl=Mass(cache,s,e,ids);ad.forward(net,pos,ts,ctrl)
        mass.append(torch.stack(ctrl.rows).reshape(net.G,net.group).mean(-1))
        del ctrl,cache,vals
    weights=torch.stack(mass).mean(0).cpu().numpy().astype(np.float64)
    return slope,weights,[x['image']for x in data]
def ranking(cache,s,e,plan):
    N=e-s
    f,ok,_=a.feats(cache,s,e,torch.float32)
    m=plan['low'];stops=[m,m*plan['k'],plan['flat']];last=max((n for n in plan['rows']['shared']if n<N),default=0)
    if last>max(stops):stops.append(min(last,int(ok.sum())))
    # The first three stops must remain identical to the independent-file ordering.
    ids=a.block(f,ok,sorted(set(stops)))
    tail=torch.ones((N,),dtype=torch.bool,device='cuda');tail[ids]=False
    unused=torch.arange(N,device='cuda')[tail]
    return torch.cat([ids,unused]).cpu().numpy()
def gather(x,ix):
    # x [H,N,D]; ix [B,N]
    return x.index_select(1,ix.flatten()).view(x.size(0),len(ix),ix.size(1),x.size(-1)).transpose(0,1)
def pack_layer(k,v,idx,s,e,verify,nums):
    x=k[0,:,s:e];y=v[0,:,s:e]
    h,n,d=x.shape
    vcs=b.expand(*b.codec(y,2,128,False)[:2],2,128,False)
    blocks=[];scales=[]
    # Repeating a retained last row, never an unretained value, leaves each live group's scale unchanged.
    for part in idx.split(4,dim=0):
        data=gather(x,part).reshape(-1,n,d)
        xx,qq,_=b.codec(data,2,128,True);blocks.append(xx);scales.append(qq)
        del data
    ids=torch.cat(blocks);params=torch.cat(scales)
    if verify:
        for j,m in enumerate(nums):
            inp=x.index_select(1,idx[j,:m])
            kc,kg,_=b.codec(inp,2,128,True)
            assert torch.equal(kc,ids[j*h:j*h+h,:m]) and torch.equal(kg,params[j*h:j*h+h,:math.ceil(m/128)])
            inp=y.index_select(1,idx[j,:m])
            assert torch.equal(b.expand(*b.codec(inp,2,128,False)[:2],2,128,False),vcs.index_select(1,idx[j,:m]))
    return ids,params,vcs
class Run:
    def __init__(self,net,cache,s,e,packed,arms):
        self.net=net;self.cache=cache;self.s=s;self.e=e;self.packed=packed;self.arms=arms
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;u=self.packed[i]
        s,e=self.s,self.e;n=e-s;K,V=self.cache[i];H=K.size(1);D=K.size(-1);B=len(self.arms)
        ids,params,vcs,ix,ns=u
        # Per-layer transient decoded arrays only.
        z=b.expand(ids,params,2,128,True).reshape(B,H,n,D)
        y=gather(vcs,ix);z[0]=K[0,:,s:e];y[0]=V[0,:,s:e]
        def join(x,vis,txt):
            return torch.cat([x[:,:,:s].expand(B,-1,-1,-1),vis,x[:,:,e:].expand(B,-1,-1,-1),txt],2)
        U=join(K,z,k);W=join(V,y,v);del y,z
        m=t.mk_mask(B,q.shape[2],U.size(2),[])
        bias=torch.where(torch.arange(n,device='cuda')[None]<ns[:,None],(n/ns.float()).log()[:,None],-torch.inf)
        m[:,:,:,s:e]=bias[:,None,None,:].to(DT)
        return t.ORIG(mod,q,U,W,m,**kw)
def generate(net,proc,paged,pack,arms,ids):
    cache,s,e,pos=paged;ctl=Run(net,cache,s,e,pack,arms)
    x=ids.expand(len(arms),-1);off=pos;past=t.DynamicCache();eos=torch.tensor(net.stop_r5,device=x.device)
    done=torch.zeros(len(arms),dtype=torch.bool,device=x.device);seq=[]
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctl
    try:
        for j in range(24):
            pp0=ad.position(net,off,x.size(1),len(arms))
            y=net.model.language_model(input_ids=x,past_key_values=past,position_ids=pp0,use_cache=True,return_dict=True)
            off+=x.size(1);z=net.lm_head(y.last_hidden_state[:,-1,:]).float()
            if j==0:
                assert torch.isfinite(z).all() and torch.equal(z[arms.index('sqrt')],z[-1])
                lp=z.log_softmax(-1);kl=(lp[0].exp()*(lp[0]-lp)).sum(-1).clamp_min(0).tolist()
            x=z.argmax(-1,keepdim=True);seq.append(x[:,0])
            done|=(x==eos[None,:]).any(-1)
            if done.all():break
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
    scores={}
    for i,(name,lst) in enumerate(zip(arms,torch.stack(seq,1).tolist())):
        n=next((i for i,v in enumerate(lst)if v in net.stop_r5),len(lst))
        scores[name]=dict(ids=lst[:n],text=proc.tokenizer.decode(lst[:n],skip_special_tokens=True).strip(),eos=n<len(lst),kl=kl[i])
    assert scores['duplicate']['ids']==scores['sqrt']['ids'] and scores['duplicate']['eos']==scores['sqrt']['eos']
    return scores
def one(net,proc,im,src,question,style,rule,c,mass,check):
    cache,s,e,pos,tpl,cut=pp.prefix(net,proc,im)
    h,n,d=cache[0][0].shape[1:];N=e-s
    t0=time.perf_counter();plan=rc.pick(rule,c,mass,N,h,d,solver.solve);elapsed=(time.perf_counter()-t0)*1.e3
    rank=ranking(cache,s,e,plan)
    rows=list(rc.support(plan,src,net.group,rank))
    # The question is only tokenized after the per-layer support is complete.
    feed,s1,e1,c1=pp.prep(net,proc,im,question,style)
    assert (s,e,cut)==(s1,e1,c1) and torch.equal(tpl['input_ids'][:,:cut],feed['input_ids'][:,:cut]) and torch.equal(tpl['pixel_values'],feed['pixel_values'])
    tokens=feed['input_ids'][:,cut:].cuda()
    arms=rc.METHODS;sets=[arms]
    if h*N*d>5300000:
        active=[k for k in arms if k not in ('bf','high','sqrt','duplicate')]
        sets=[['bf','high']+active[i:i+6]+['sqrt','duplicate']for i in (0,6)]
    if h*N*d>13000000:
        active=[k for k in arms if k not in ('bf','high','sqrt','duplicate')]
        sets=[['bf','high']+active[i:i+3]+['sqrt','duplicate']for i in (0,3,6,9)]
    out={}
    for group in sets:
        pack=[]
        for i,((k,v),row) in enumerate(zip(cache,rows)):
            sizes=[len(row[m])for m in group]
            assert sizes==[plan['rows'][m][i//net.group] for m in group]
            ix=torch.tensor(np.stack([np.pad(row[m],(0,N-len(row[m])),mode='edge')for m in group]),device='cuda',dtype=torch.long)
            packed=pack_layer(k,v,ix,s,e,check and i%net.group==0,sizes)
            pack.append((*packed,ix,torch.tensor(sizes,device='cuda')))
        ans=generate(net,proc,(cache,s,e,pos),pack,group,tokens)
        if check:
            assert ans==generate(net,proc,(cache,s,e,pos),pack,group,tokens)
        for key,v in ans.items():
            if key in out:assert v==out[key]
            out[key]=v
        del pack,packed
    assert set(out)==set(arms)
    for m in ['single','att_binary','prefix','direct','weighted','flat','shared']:
        for key in ['single','att_binary','prefix','direct','weighted','flat','shared']:
            if plan['rows'][key]==plan['rows'][m]:assert out[m]['ids']==out[key]['ids']
    return dict(plan=plan,output=out,nonvisual=n-N,solve_ms=elapsed,subbatches=len(sets),control=True)
@torch.inference_mode()
def main():
    job,model,cal=sys.argv[1:4];d=Path(job);d.mkdir(exist_ok=False)
    cfg=Path(cal)/'choice.json';rule=json.loads(cfg.read_bytes())
    net,proc=ad.load(model);st=time.time()
    assert model!='pali' and net.G==rule['n']
    c,mass,seen=calibrate(net,proc,cal)
    sets=os.environ.get('R5_FRESH','doc:96,chart:192').split(',')
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),choice=sha(cfg),row=sha(rc.__file__),solver=sha(solver.__file__),
        prefix=sha(pp.__file__),c=c.tolist(),mass=mass.tolist(),sets=sets,calibration=seen,methods=rc.METHODS))
    print('calibrated',model,c,mass,flush=True);j=0
    for setting in sets:
        tag,num=setting.split(':');stem='doc_fresh96' if tag=='doc' else 'chart_fresh192'
        rows=t.questions(stem+'.json');style='doc' if tag=='doc' else 'text'
        with zipfile.ZipFile(stem+'.zip') as archive:
            meta=json.loads(archive.read('index.json'))
            for i in range(int(num)):
                rec=rows[i];ind=meta[rec['index']]
                assert rec['id']==ind['id'] and len(rec['qs'])==1
                u=rec['qs'][0];raw=archive.read(rec['id']+'.jpg');src=hashlib.sha256(raw).hexdigest()
                assert src==ind['sha'] and src not in seen
                im=Image.open(io.BytesIO(raw)).convert('RGB')
                ans=one(net,proc,im,src,u['q'],style,rule,c,mass,i==0)
                ans.update(src=src,qid=u['id'],set=tag,index=i)
                write(d/f'i{j:04d}.json',ans);j+=1
                print(j,tag,ans['plan']['N'],round(time.time()-st,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j)
if __name__=='__main__':main()