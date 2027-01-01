"""Four-way box-label interventions. Write only to local private files."""
from setup_model import *
import random
random.seed(61321)
# Every source row pair crosses all four cyclic offsets of a random placement in V.
def plan():
    out=[]
    for a,b in combinations(range(4),2):
        draw=lambda:random.sample(range(4),4)
        perm=draw()
        for j in range(4):
            loc=[(i+j)%4 for i in perm]
            people,values,L=draw(),draw(),draw()
            R=[L[loc.index(i)]for i in range(4)]
            def swap(x):return [L[b] if t==L[a] else L[a] if t==L[b] else t for t in x]
            out.append([(people,values,swap(L) if u else L,swap(R) if v else R,[people[a],people[b]],loc)
                        for u,v in product([0,1],repeat=2)])
    return out
def cell(r,symbols):
    people,values,L,R,targets,loc=r
    first,second=table(''.join('ABCD'[t]for t in people),values,[symbols[i]for i in L],[symbols[i]for i in R])
    y=[values[R.index(L[people.index(i)])] for i in range(4)]
    ys=[values[people.index(i)]for i in range(4)]
    return first,second,y,targets,ys,[values.index(i)for i in y]
orig=q2.eager_attention_forward
capture={}
def tap(module,q,k,v,mask,**kw):
    out,w=orig(module,q,k,v,mask,**kw)
    n,h=q.shape[0]//4,q.shape[1]
    idx=module.layer_idx
    kr=k[:,:,code_pos,:].unflatten(0,(n,4))
    assert torch.equal(kr,kr[:,0:1].expand_as(kr))
    kr=kr[:,0].repeat_interleave(h//k.shape[1],1)
    qr=q[:,:,-1,:].unflatten(0,(n,4))
    lp=torch.einsum('nqhd,nhcd->nqhc',qr.double(),kr.double())*module.scaling
    check=w[:,:,-1,code_pos].unflatten(0,(n,4)).double()
    # Only compare ratios when the native FP32 denominator is normal; never divide subnormals.
    mass=check.sum(-1,keepdim=True)
    supported=mass[...,0]>=torch.finfo(torch.float32).tiny
    ratios=check[supported]/mass[supported]
    err=(lp[supported].softmax(-1)-ratios).abs().max().item() if supported.any() else 0.
    # Recompute the native dot product with its original shape. Check full softmax exactly.
    raw=q@k.repeat_interleave(h//k.shape[1],1).transpose(-1,-2)*module.scaling
    reproduced=(raw+mask).softmax(-1) if mask is not None else raw.softmax(-1)
    assert torch.equal(w,reproduced)
    fl=raw[:,:,-1,code_pos].unflatten(0,(n,4)).double()
    bound=(2**-24*70/(1-2**-24*70))*torch.einsum('nqhd,nhcd->nqhc',qr.double().abs(),kr.double().abs())*module.scaling
    assert ((fl-lp).abs()<=bound+1.e-12).all()
    native_err=(fl[supported].softmax(-1)-ratios).abs().max().item() if supported.any() else 0.
    assert native_err<1.e-5,(idx,err,native_err,mass.min().item())
    if bx_debug and err>1e-4:print('precision',idx,err,native_err,float(mass.min()),float(lp.abs().max()),float((lp-fl).abs().max()),flush=True)
    if not supported.all():
        assert float(mass[~supported].max())<torch.finfo(torch.float32).tiny
    capture[idx]=(qr.numpy().copy(),kr.numpy().copy(),err,module.scaling,int((~supported).sum()),native_err)
    return out,w
def measure(symbols,split,design,path):
    global code_pos,bx_debug
    emit=lambda *a:print(*a,flush=True)
    records=[]
    start=time.monotonic()
    common=run(block(intro,1))
    for bx,block_set in enumerate(design):
        bx_debug=(bx==0)
        packed=[cell(r,symbols)for r in block_set]
        x=rows([intro+p for p,v,*_ in packed])
        y=rows([v for p,v,*_ in packed])
        for p,v,*_ in packed:
            for qq in questions:assert ids(intro+p+v+qq)==ids(intro+p)+ids(v)+ids(qq)
        # Only the two swapped box labels can differ in the two tables.
        assert [int((x[j]!=x[0]).sum()) for j in range(4)]==[0,0,2,2]
        assert [int((y[j]!=y[0]).sum()) for j in range(4)]==[0,2,0,2]
        code_pos=torch.where((y[0,:,None]==digits).any(-1))[0]
        assert len(code_pos)==4 and torch.equal(y[:,code_pos],y[:1,code_pos].expand(4,-1))
        code_pos=code_pos+x.shape[1]
        u=len(ids(intro));n=x.shape[1]
        first=run(x[::2,u:],fan(common,2))
        h=fan(first,2)
        if split:
            # Produce each V just once. Swap P at the same batch indices before using it.
            va=tail(run(y[:2],byrow(h,[0,0]),[(u,n)]),n)
            vb=tail(run(y[:2],byrow(h,[2,2]),[(u,n)]),n)
            assert gap(va,vb)==0
            past=cat(h,byrow(va,[0,1,0,1]))
        else:past=run(y,h)
        if split:
            for pair in past:
                for u in pair:assert torch.equal(u[:2,:,x.shape[1]:],u[2:,:,x.shape[1]:])
        capture.clear()
        q2.eager_attention_forward=tap
        try:z=run(question.repeat(4,1),fan(past),score=True)
        finally:q2.eager_attention_forward=orig
        assert len(capture)==24
        zz,valid=output(z)
        # One-shot numerical check at the first block of each condition.
        native_gap=None
        if bx==0:
            full=torch.cat((torch.cat((x,y),1).repeat_interleave(4,0),question.repeat(4,1)),1)
            t=full.shape[1]
            m=torch.triu(torch.full((t,t),-torch.inf),1)
            if split:m[x.shape[1]:x.shape[1]+y.shape[1],len(ids(intro)):x.shape[1]]=-torch.inf
            one=model.lm_head(model.model(input_ids=full,use_cache=False,attention_mask={'full_attention':m[None,None]}).last_hidden_state[:,-1])
            native_gap=(z-one).abs().max().item()
            assert native_gap<.002 and torch.equal(z.argmax(1),one.argmax(1))
        ys=np.array([s[2]for s in packed])
        a,b=packed[0][3]
        assert np.all(ys[0]==ys[3]) and np.all(ys[1]==ys[2]) and set(np.where(ys[0]!=ys[1])[0])=={a,b}
        qs=np.stack([v[0]for v in capture.values()],axis=0).astype('float64') # layer,cell,query,head,dim
        ks=np.stack([v[1]for v in capture.values()],axis=0).astype('float64') # layer,cell,head,row,dim
        scale=capture[0][3]
        basis=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])*.25
        components=[]
        for target in (a,b):
            i,j=np.array(packed[0][5])[target],np.array(packed[1][5])[target]
            q=qs[:,:,target]
            d=ks[:,:,:,i]-ks[:,:,:,j]
            coeff=lambda u:np.einsum('bc,lchd->blhd',basis,u)
            Q,D=coeff(q),coeff(d)
            terms=np.stack([(Q[u]*D[v]).sum(-1)*scale for u,v in ((1,2),(3,0),(0,3),(2,1))])
            real=np.einsum('lchd,lchd,c->lh',q,d,basis[3])*scale
            assert np.abs(terms.sum(0)-real).max()<1e-8
            if split:assert np.abs(terms[2:]).max()<1e-12
            components.append(terms)
        records.append(dict(score=zz,valid=valid,truth=ys,physical=packed[0][4],targets=[a,b],
                     delta=components,gap=native_gap,native_err=max(v[5]for v in capture.values()),subnormal=sum(v[4]for v in capture.values()),attention_gap=max(v[2]for v in capture.values())))
        if (bx+1)%6==0:emit(symbols,split,bx+1,round(time.monotonic()-start,1))
    put(Path(path)/(symbols+('_split' if split else '_causal')+'.json'),records)
if __name__=='__main__':
    design=plan()
    for syms in ('1234','KMRT'):
        for split in (True,False):measure(syms,split,design,sys.argv[1])
