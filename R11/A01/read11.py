"""Offset applied after scaling; masked visual slots are never resurrected. No cross-history donors."""
from cal11 import *
import engine4 as e,batch8 as bt,qq10
def shifts(rule,layout,r,g,fold):
    if layout[g][0]!=1:return [0.]*len(fold['C'][str(r)])
    v=fold['C'][str(r)]
    if rule=='C':return v
    if rule=='AVG1':return [fold['AVG1']]*len(v)
    if rule=='-C':return [-z for z in v]
    return [0.]*len(v)
def field(cn,p,fold,plans):
    cn.s=p.s;cn.cut=p.start;cn.per={};cn.donor={}
    m=p.model;own=m.rule['owner'];cn.calls=0;cn.audit=[]
    cn.profile=False
    for r in m.rule['full']:
        g=own[r]
        lev=[shifts(rule,v,r,g,fold) for _,v,rule in plans]
        cn.per[r]=torch.tensor(lev,device='cuda',dtype=torch.bfloat16)
        inds=[i for i,(_,v,rule)in enumerate(plans)if rule=='ORACLE'and v[g][0]==1]
        if inds:cn.donor[r]=(torch.tensor(inds,device='cuda'),p.full[g][0][:,:,p.s:].float())
    return cn
def apply(cn,orig,mod,i,q,K,V,mask,kw,omit):
    kw.pop('is_causal',None)
    assert not kw.get('softcap')and not kw.get('dropout',0)
    if i not in cn.per:return orig(mod,q,K,V,mask,is_causal=False,**kw)
    B,H,n,d=q.shape;h=K.size(1)
    assert H%h==0 and cn.per[i].shape==(B,h)
    s,N=cn.s,cn.cut
    bias=cn.per[i].repeat_interleave(H//h,-1).reshape(B,H,1,1)
    if i in cn.donor:
        idx,ref=cn.donor[i]
        q0=q.index_select(0,idx).reshape(-1,h,n*(H//h),d).float()*kw['scaling']
        k0=K.index_select(0,idx)[:,:,s:N].float()
        diff=((q0@ref.transpose(-1,-2)).logsumexp(-1)-(q0@k0.transpose(-1,-2)).logsumexp(-1)).reshape(-1,H,n,1)
        bias=bias.expand(-1,-1,n,1).clone();bias.index_copy_(0,idx,diff.to(q.dtype))
    # R10 masks are additive and all prefix visual positions are visible.
    merged=mask.expand(-1,H,-1,-1).contiguous()
    merged[...,s:N]+=bias
    y,w=orig(mod,q,K,V,merged,is_causal=False,**kw)
    if omit:
        # Preserve the native, mask-free baseline kernel on Q's single incremental steps.
        ybase=orig(mod,q,K,V,None,is_causal=False,**kw)[0]
        yzero=orig(mod,q,K,V,torch.zeros_like(merged),is_causal=False,**kw)[0]
        y=(ybase.float()+(y.float()-yzero.float())).to(y.dtype)
    if cn.profile:
        cn.audit.append((int(i),n,float(bias.abs().max()),float(mask[...,s:N].abs().max())))
    cn.calls+=1
    return y,w
class G(bt.Replay):
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return e.ORIG(mod,q,k,v,attention_mask,**kw)
        assert i==len(self.seen)and self.history+q.size(2)==k.size(2)
        self.seen.append(i);owner=self.p.model.rule['owner'][i]
        a,b=self.tables[owner];K=torch.cat((a,k),2);V=torch.cat((b,v),2)
        B,H,T,D=q.shape
        mask=torch.zeros((B,1,T,K.size(2)),dtype=q.dtype,device=q.device)
        mask[:,:,:,self.cut:self.cut+self.maxlen]=self.padmask[:,None,None,:]
        if T>1:mask[:,:,:,-T:]+=torch.full((T,T),-torch.inf,device=q.device,dtype=q.dtype).triu_(1)
        return apply(self,e.ORIG,mod,i,q,K,V,mask,kw,False)
class Q(qq10.Replay):
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;self.seen+=1
        assert i==self.seen-1 and q.size(0)==self.B and q.size(1)==28 and q.size(-1)==128
        assert k.shape==v.shape==(self.B,4,self.past+q.size(2),128)and not kw.get('sliding_window')
        assert math.isclose(float(kw['scaling']),128**-.5)
        K=torch.cat((qq10._pick(self.tables,i,0),k),2)
        V=torch.cat((qq10._pick(self.tables,i,1),v),2)
        return apply(self,self.m.native_op,mod,i,q,K,V,self.mask,kw,self.B==1 and self.past>0 and q.size(2)==1)
def make(p,plans,fold):
    m=p.model
    if m.tag=='Q':
        rec=qq10.from_archive(m,p.s,p.N,p.delta,p.src)
        return field(Q(rec,[item[0]for item in plans]),p,fold,plans)
    tables=[];bias=[]
    for s in range(len(m.rule['price'])):
        vals=[v[s]for v,_,_ in plans]
        tables.append(tuple(f[0].expand(len(plans),-1,-1,-1)if all(z.data_ptr()==f[0].data_ptr()for z in f)else torch.cat(f,0)for f in zip(*vals)))
        bias.append(torch.zeros((len(plans),p.start),dtype=e.DT,device='cuda'))
    return field(G(m,tables,bias,p.start),p,fold,plans)
def mode_for(g):
    return {'IP':'IP','CONST12':'CONST12'}.get(g,'LS')
def shelf_cols(sh,v,g):
    if g not in ('CONST1','IP1'):return sh.layout(v,mode_for(g))
    return [tuple(sh.col(s,k,b,('CONST12'if g=='CONST1'else'IP') if not k and b==1 else'LS')for k,b in enumerate(a))for s,a in enumerate(v)]
def cal_full(p,sh,pl,fit,j,seq,T,z,folder,batch=8):
    names=list(pl['layouts'])
    # Matched reference, identical 1/2 bit V per within-panel K swap.
    req=list(dict.fromkeys([v['H']for v in pl['panels'].values()]+[k for v in pl['panels'].values()for k in v['K']+v['V']]+['12','21']))
    costs=[];packs={};inputs={};result={k:{}for k in req};paths={}
    for name in req:
        layout=pl['layouts'][name]
        k=pl['cert'][name]['sha']
        if k not in packs:
            s=time.monotonic();pk,meta=c.store_one(sh,folder,layout,'LS')
            costs.append(clock()-s)
            packs[k]=pk[1];inputs[k]=meta
        for g in ['0','C']:
            alias=(k,g if pl['cert'][name]['global_K1']else'0')
            paths.setdefault(alias,[]).append([name,g])
    for p0 in pl['panels'].values():
        sizes={inputs[pl['cert'][nm]['sha']]['bytes']for nm in p0['K']+p0['V']}
        assert len(sizes)==1
    order=list(paths);calls=[]
    f=(p.full,[[16,16]]*len(p.full),'0')
    for t in range(0,len(order),batch-2):
        keys=order[t:t+batch-2]
        todo=[(packs[k],inputs[k]['layout'],g)for k,g in keys]
        tasks=[f]+todo+[f]*(batch-1-len(todo))
        a=clock();replay=make(p,tasks,fit['loo'][j])
        y=x.ready(replay,seq,T)
        assert torch.equal(y[0],y[-1])
        for i,k in enumerate(keys):
            value=x.loss(y[0],y[i+1]).tolist()
            assert np.isfinite(value).all()and min(value)>-1e-9
            for name,g in paths[k]:result[name][g]=value
        calls.append(dict(n=len(keys),sec=clock()-a,teacher_single=float(x.loss(z,y[0]).mean()),max_delta=float((y[0]-z).abs().max())))
        del replay,y
    return dict(inputs=inputs,raw=result,order=order,pack_s=sum(costs),width=batch,calls=calls)

@torch.no_grad()
def run_full(job,tag,local='predictions.local.lock.json',batch='10'):
    import fit11
    check();d=Path(job);d.mkdir()
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(1)
    prev=rd(local);assert prev['layouts']==digest('layouts.lock.json')and len(prev['cells'])==8
    m=x.make_model(tag)
    if tag!='Q':
        import archive
        archive.strip(m)
    write(d/'env.json',dict(**jobenv(m),local=digest(local)))
    for unit in [k for k in prev['cells']if k.startswith(tag+'_')]:
        pl,fit=fit11.config(unit);folder=d/unit;folder.mkdir()
        values={}
        for j in range(12):
            t=clock();p,seq,T,z,cap=get(m,j)
            sh=c.Shelf(p,pl['codec'])
            y=cal_full(p,sh,pl,fit,j,seq,T,z,folder/'files'/str(j),int(batch))
            for name,item in y['raw'].items():
                for g,losses in item.items():values.setdefault(name,{}).setdefault(g,[]).append(float(np.mean(losses)))
            y.update(src=p.src,T=T,history=key(seq),sec=clock()-t,peak=torch.cuda.max_memory_allocated())
            write(folder/f'i{j:02d}.json',y)
            print(unit,j,round(y['sec'],2),y['peak']>>20,flush=True)
            del p,cap,z,y,sh
        write(folder/'result.json',dict(local=digest(local),cell=unit,kl=values,locked=fit11.utc()))
    print('completed',job)
if __name__=='__main__':run_full(*sys.argv[1:])