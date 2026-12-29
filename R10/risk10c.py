"""Pure CAL12-only risk and static selection. No DEV operations or labels."""
from theory10 import *
import dp10 as dp
from collections import defaultdict
def prices(m):
    y=m.rule['price'];w=[u//min(y)for u in y];assert all(a*min(y)==v for a,v in zip(w,y))
    return w,m.rule['sources']['global']
def meta(m,codec,rate):
    w,G=prices(m)
    return dp.spec(m.tag,codec,rate,w,G,m.rule['owner'],W['spec'][m.tag]['joint']if m.tag!='Q'else None)
def st(r):return str(r)
def start_data(m,j,d):
    args=readcal(d,m,j)
    if m.tag=='Q':args[0].n=args[0].N;args[0].blocks=args[0].full
    return args
def build_q(m,d):
    import qq10
    for j in range(12):
        t=clock();p=get(m,j,True);x,T=teacher(p)
        z,con=watch(p,x,T)
        assert torch.equal(z,ready(rows(p,[(p.start,p.full)]),x,T)[0])
        name=savecal(p,x,T,z,con,d,j)
        write(d/f'i{j:04d}.json',dict(j=j,src=p.src,T=T,history=key(x),tensor=name,elapsed=clock()-t,N=p.N,s=p.s,delta=p.delta))
        del p,z,con
        print('Q/cal',j,T,round(clock()-t,2),flush=True)
    write(d/'cal.lock.json',dict(utc=time.time(),protocol=digest('protocol.lock.json'),digests={f.name:digest(f)for f in sorted(d.glob('*.json'))}))
def shift_cal(m,caldir,d):
    page=[]
    for j in range(12):
        p,x,T,_,cap=start_data(m,j,caldir)
        sh=Shelf(p,'rtn')
        means=[];recs=[]
        for r in m.rule['full']:
            s=m.rule['owner'][r];a=group_fields(p,cap[r],s,T)
            Z=a.z.double();lp=Z.log_softmax(-1)
            h=(lp.exp()*(lp+math.log(p.N))).sum(-1)/math.log(p.N)
            scores=[]
            for b in range(1,6):
                v=a.q@sh.col(s,0,b,'RTN')[0,:,p.s:].float().transpose(-1,-2)
                delta,mu,gap,var=exact(Z,v)
                scores.append(float(delta.mean()))
                recs.append(dict(layer=r,src=s,b=b,h=h.tolist(),delta=delta.tolist(),mu=mu.tolist(),gap=gap.tolist(),var=var.tolist()))
            means.append(scores)
        page.append(np.mean(means,axis=0).tolist())
        write(d/f'shift{j:02d}.json',dict(src=p.src,records=recs,mean=page[-1]))
    shifts=(-np.mean(page,axis=0)).astype('<f4').tolist()
    write(d/'shift.lock.json',dict(applied_BF16=torch.tensor(shifts,dtype=torch.bfloat16).float().tolist(),shifts=shifts,means=page,utc=time.time(),protocol=digest('protocol.lock.json')))
    return shifts
def replay(m,p,arms,codec,shifts=None):
    # Each arm consists of (decoded physical entries, plan, rule). No inactive image masks.
    if m.tag=='Q':
        import qq10
        return qq10.Replay(p,[r[0]for r in arms])
    n=len(arms);tables=[];bias=[]
    for s in range(len(p.full)):
        cols=[a[0][s]for a in arms]
        tables.append(tuple(col[0].expand(n,-1,-1,-1)if all(t.data_ptr()==col[0].data_ptr()for t in col)else torch.cat(col,0)for col in zip(*cols)))
        # Segment translation added at final attention scores, with no change to image conditional scores.
        if codec=='rtn':
            z=torch.zeros((n,p.start),device='cuda',dtype=torch.float32)
            if s in m.rule['sources']['global']:
                levels=[shifts[a[1][s][0]-1]if a[2]=='SHIFT'and a[1][s][0]!=16 else 0. for a in arms]
                z[:,p.s:]=torch.tensor(levels,device='cuda')[:,None]
        else:z=torch.zeros((n,p.start),device='cuda',dtype=DT)
        bias.append(z)
    if codec=='rtn':return RTNReplay(m,tables,bias,p.start)
    return bt.Replay(m,tables,bias,p.start)
class RTNReplay(bt.Replay):
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return e.ORIG(mod,q,k,v,attention_mask,**kw)
        assert i==len(self.seen)and self.history+q.size(2)==k.size(2) and not kw.get('softcap')
        self.seen.append(i);owner=self.p.model.rule['owner'][i]
        a,b=self.tables[owner];K=torch.cat((a,k),2);V=torch.cat((b,v),2)
        B,H,T,D=q.shape
        mask=torch.zeros((B,1,T,K.size(2)),dtype=q.dtype,device=q.device)
        mask[:,:,:,:a.size(2)]=self.bias[owner][:,None,None,:].to(q.dtype)
        mask[:,:,:,a.size(2):a.size(2)+self.maxlen]=self.padmask[:,None,None,:]
        if T>1:mask[:,:,:,-T:]+=torch.full((T,T),-torch.inf,device=q.device).triu_(1)
        kw.pop('is_causal',None)
        return e.ORIG(mod,q,K,V,mask,is_causal=False,**kw)
def cal_batches(p,x,T,zf,items,codec,shifts,batch):
    # Insert a repeated full teacher at both ends. Compare only same-shape distributions.
    m=p.model;S=len(p.full)
    full=(p.full,[[16,16]]*S,'BF16');ans=[];err=[];calls=0
    for j in range(0,len(items),batch-2):
        entries=items[j:j+batch-2]
        stack=[full]+entries+[full]*(batch-1-len(entries))
        t=clock();ctrl=replay(m,p,stack,codec,shifts)
        z=ready(ctrl,x,T)
        assert torch.equal(z[0],z[-1])
        if not calls:check=dict(logits=float((z[0]-zf).abs().max()),kl=float(loss(zf,z[0]).mean()),
                               hash=H(blob(z[0])),same=bool(torch.equal(zf.argmax(-1),z[0].argmax(-1))))
        vals=[]
        for lo in range(1,len(entries)+1,4):
            vals.extend(loss(z[0],z[lo:min(lo+4,len(entries)+1)]).tolist())
        assert len(vals)==len(entries) and min(map(min,vals))>=-1.e-9
        ans.extend(vals);err.append(dict(sec=clock()-t,n=len(entries),ix=j));calls+=1
        del z,ctrl,stack
    return np.array(ans),dict(calls=calls,n=len(items),batch=batch,tokens=T,times=err,teacher=check)
def single_curves(p,x,T,zf,sh,codec,shifts,batch):
    m=p.model;S=len(p.full);G=sh.G
    gains=['RTN','SHIFT']if codec=='rtn'else ['LS','IP']if m.tag=='Q'else ['LS','IP','CONST12']
    J=W['spec'][m.tag]['initial']['1.25']['J']if m.tag!='Q'else None
    ans={};cost={}
    for name in (['CF','CC']if codec=='rot'and m.tag!='Q'else['CF']):
        p0=[[16,16]]*S if name=='CF'else J
        cache={};items=[];lookup={};tag0={}
        for mode in gains[:2]if name=='CC'else gains:
            tag0[mode]=[[-1]*25 for _ in range(S)]
            anchor=p.full if name=='CF'else sh.layout(J,mode)
            def add(v,pack,token):
                if token not in cache:
                    cache[token]=len(items)
                    items.append((pack,v,mode))
                return cache[token]
            lookup[mode]=add(p0,anchor,('baseline',mode))if name=='CC'else None
            for s in range(S):
                for j,u in enumerate(dp.ACTIONS):
                    if name=='CC' and list(u)==p0[s]:
                        tag0[mode][s][j]=lookup[mode];continue
                    v=p0.copy();v[s]=list(u)
                    actual=mode if s in G else gains[0]
                    if mode=='CONST12'and u[0]>2:actual='LS'
                    token=(mode if name=='CC'else actual,s,j)
                    pack=anchor.copy()
                    pack[s]=tuple(sh.col(s,q,b,mode)for q,b in enumerate(u))
                    tag0[mode][s][j]=add(v,pack,token)
        vals,tm=cal_batches(p,x,T,zf,items,codec,shifts,batch)
        curves={m0:vals[np.asarray(ids)].mean(-1).tolist()for m0,ids in tag0.items()}
        if name=='CC':
            assert all(abs(curves[g][s][dp.ACTIONS.index(tuple(J[s]))]-vals[lookup[g]].mean())<1e-10 for s in range(S)for g in curves)
        ans[name]=dict(curves=curves,ids=tag0,tokens=vals.tolist(),anchors=lookup)
        cost[name]=tm
        del cache,items
    return ans,cost

def proxy(p,cap,T,sh,ends,rules,shift):
    """All visible reference readers; equal positions within each head, equal readers. Metrics for T prediction slots."""
    per=defaultdict(dict)
    den=sum(p.full[s][0][:,:,p.s:].double().square().sum()for s in sh.G)
    out={g:{}for g in rules}
    def o1(s,v,g):
        k,b=v
        return (s,k,b,g)
    for r,qkv in cap.items():
        s=sh.m.rule['owner'][r]
        assert s in sh.G
        a=group_fields(p,qkv,s,T)
        com={};bf=a.t+a.alpha[...,None]*(a.m-a.t);tone=(a.m-a.t).square().sum(-1)
        for g in rules:
            for k,b in sorted({tuple(x[s])for x in ends.values()}):
                id0=(k,g)
                if id0 not in com:
                    k1=sh.col(s,0,k,g)[0,:,p.s:].float()
                    z=a.q@k1.transpose(-2,-1)
                    if g=='SHIFT':z=z+float(torch.tensor(shift[k-1],dtype=torch.bfloat16))
                    y=(z.logsumexp(-1)-a.T).sigmoid()
                    loss_a=(y-a.alpha).square()
                    com[id0]=(z.softmax(-1),y,loss_a.mean(),(loss_a*tone).mean(),(k1-a.K).double().square().sum())
                prob,y,mass,alph,mse=com[id0]
                v1=sh.col(s,1,b,g)[0,:,p.s:].float()
                err=(a.t+y[...,None]*(prob@v1-a.t)-bf).square().sum(-1).mean()
                per[o1(s,(k,b),g)][r]=[mass,alph,err,mse]
    keys=list(per)
    t=torch.stack([torch.stack([torch.stack(v)for v in per[k].values()]).sum(0)for k in keys]).cpu().numpy()
    loss={k:v for k,v in zip(keys,t)}
    for g in rules:
        for hk,layout in ends.items():
            mass0=pa=eu=mse=0.
            for s in sh.G:
                ma,aa,uu,mm=loss[o1(s,layout[s],g)]
                mass0+=ma;pa+=aa;eu+=uu;mse+=mm/sh.m.rule['owner'].count(s)
            out[g][hk]=dict(mass=mass0/len(cap),alpha=pa/len(cap),out=eu/len(cap),mse=mse/float(den))
    return out
def lock_predict(m,d,cdir,codec,shifts):
    prev=[rd(d/f'i{j:04d}.json')for j in range(12)]
    cf={k:[r['risk']['CF']['curves'][k]for r in prev]for k in prev[0]['risk']['CF']['curves']}
    cc={k:[r['risk']['CC']['curves'][k]for r in prev]for k in ['LS','IP']}if 'CC'in prev[0]['risk']else None
    rates=[1.5,2.]if codec=='rtn'else [1.25,1.5]
    times=[];plans={};endpoints={}
    for b in rates:
        t=clock();q=meta(m,codec,b);a=dp.make(q,cf if b!=2. else {},cc if b==1.25 else None)
        plans[b]=a;endpoints.update(a['endpoints']);times.append(clock()-t)
        print('planned',b,len(a['pool']),len(a['pairs']),flush=True)
    origin=[dict(src=x['src'],T=x['T'],x=x['history'])for x in prev]
    tt=[];pr=[];rules=plans[1.5]['meta']['rules']
    for j in range(12):
        t=clock();p,x,T,z,cap=start_data(m,j,cdir)
        sh=Shelf(p,codec)
        pr.append(proxy(p,cap,T,sh,endpoints,rules,shifts))
        tt.append(clock()-t)
        del sh,p,cap
    for b,plan in plans.items():
        local={g:{k:{a:[z[g][k][a]for z in pr]for a in ('alpha','mass','out','mse')}for k in plan['endpoints']}for g in rules}
        dp.lock_local(d/str(b),plan,local,origin,digest('protocol.lock.json'))
    write(d/'predictions.lock.json',dict(time=time.time(),protocol=digest('protocol.lock.json'),local={str(b):digest(d/str(b)/'predictions.lock.json')for b in rates},
        curves={str(j):digest(d/f'i{j:04d}.json')for j in range(12)},dp_s=times,proxy_sec=tt))
    return rates
def full_candidates(m,d,cdir,codec,shifts,rates,batch):
    for b in rates:
        plan=dp.read_local(d/str(b))['plan']
        rules=plan['meta']['rules'];pool=plan['pool']
        cal={g:{k:[]for k in pool}for g in rules}
        for j in range(12):
            t=clock();p,x,T,z,cap=start_data(m,j,cdir);sh=Shelf(p,codec)
            measured={};timing={}
            for g in rules:
                ts=clock();params=[(sh.layout(v,g),v,g)for v in pool.values()]
                setup=clock()-ts
                v,times=cal_batches(p,x,T,z,params,codec,shifts,batch)
                for k,y in zip(pool,v):cal[g][k].append(float(y.mean()))
                timing[g]=dict(construct_s=setup,**times);measured[g]=v.tolist()
                del params
            write(d/str(b)/f'full{j:02d}.json',dict(src=p.src,keys=list(pool),items=measured,times=timing,elapsed=clock()-t,peak=torch.cuda.max_memory_allocated()))
            print('whole',b,j,round(clock()-t,1),flush=True)
            del sh,p,cap
        dp.lock_pool(d/str(b),cal);a=dp.load(d/str(b))
        print('frozen',b,len(a['deploy']),flush=True)
def fullrun(m,job,cdir,codec,batch):
    d=Path(job);d.mkdir()
    if m.tag=='Q':
        if cdir=='internal':
            cdir=d/'reference';cdir.mkdir()
            build_q(m,cdir)
    if Path(job+'_kernel.json').exists():write(d/'kernel.json',rd(job+'_kernel.json'))
    k=rd(Path(cdir)/'cal.lock.json')
    assert k['protocol']==digest('protocol.lock.json')and all(digest(Path(cdir)/f)==v for f,v in k['digests'].items())
    write(d/'env.json',dict(**stamp(m),cal=digest(Path(cdir)/'cal.lock.json'),batch=batch,codec=codec,dp=digest(dp.__file__)))
    shifts=shift_cal(m,cdir,d)if codec=='rtn'else None
    for j in range(12):
        t=clock();torch.cuda.reset_peak_memory_stats()
        p,x,T,z,cap=start_data(m,j,cdir)
        sh=Shelf(p,codec,d/'columns'/str(j))
        v,cost=single_curves(p,x,T,z,sh,codec,shifts,batch)
        out=dict(j=j,src=p.src,T=T,N=p.N,s=p.s,history=key(x),risk=v,schedule=cost,peak=torch.cuda.max_memory_allocated(),sec=clock()-t,columns=sh.columns)
        write(d/f'i{j:04d}.json',out)
        print('curves',j,round(out['sec'],2),out['peak']>>20,flush=True)
        del sh,p,z,cap,v,cost,out
    rates=lock_predict(m,d,cdir,codec,shifts)
    full_candidates(m,d,cdir,codec,shifts,rates,batch)
    print('completed',job)
@torch.no_grad()
def runrisk(job,tag,cdir,codec='rot',batch='34'):
    torch.backends.cuda.matmul.allow_tf32=False
    m=make_model(tag)
    if tag!='Q':
        import archive,aa10_hfproof
        archive.strip(m)
        if codec=='rot':write(job+'_kernel.json',aa10_hfproof.check(m))
    fullrun(m,job,cdir,codec,int(batch))
if __name__=='__main__':runrisk(*sys.argv[1:])
