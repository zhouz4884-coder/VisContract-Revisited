"""Qwen2.5-VL-7B ordinary source-to-query diagnostic, independent of KV sharing."""
import sys,os,time,json,math,hashlib,contextlib,inspect,io,zipfile,platform
from types import SimpleNamespace
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent
R8=Path(os.environ.get('Q9_R8',HERE.parent/'R8')).resolve()
sys.path.insert(0,str(R8))
import bits,dialog_io as io8
import q9_codec as codec
L=28;H=4;D=128;R=19;A=(11,15);POST=23;DT=torch.bfloat16
# 3 and 2 denote bits per scalar, BF means unmodified, lo/hi bracket 3-bit cost.
def layout(bg='3',**kw):
    y=[bg]*L
    if 'up'in kw:y[:R]=[kw['up']]*R
    if 'a'in kw:
        for i in A:y[i]=kw['a']
    if 'r'in kw:y[R]=kw['r']
    if 'post'in kw:y[POST]=kw['post']
    return tuple(y)
def designs():
    return dict(full=layout('F'),u33=layout(),u22=layout('2'),lo=layout('lo'),hi=layout('hi'),
      loF=layout(up='lo',r='F'),hiF=layout(up='hi',r='F'),q3F=layout(r='F'),q2F=layout(up='2',r='F'),
      upF=layout(up='F',r='F'),after=layout(post='F'),
      grid00=layout(a='2',r='2'),grid10=layout(r='2'),grid01=layout(a='2'),grid11=layout())
LAY=designs()
# name, physical layout, query intervention, donor (same suffix, first answer position only)
ARMS=[(k,k,'natural',k) for k in LAY]
for name in ('u33','u22','lo'):
    for op in ('fixQ','fixKV','both','sham','alpha'):
        ARMS.append((name+'_'+op,name,op,'full'))
for op in ('self','noop'):ARMS.append(('u33_'+op,'u33',op,'u33'))
for mode in ('lock','wrong','mass'):
    for ij in ('00','10','01','11'):
        ARMS.append((mode+ij,'grid'+ij,mode,'grid00'))
ARMS.append(('dup','full','natural','full'))
NAMES=[v[0]for v in ARMS];INDEX={k:i for i,k in enumerate(NAMES)}
assert len(set(NAMES))==len(NAMES)
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(path):return sha(Path(path).read_bytes())
def tensor_id(x):return sha(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
def clock():
    if torch.cuda.is_available():torch.cuda.synchronize()
    return time.perf_counter()
def save(path,z):
    with Path(path).open('x',encoding='utf8')as f:json.dump(z,f,ensure_ascii=False,allow_nan=False,indent=1)
def maxmin(x):
    # Projected input descriptors, no answer or question. In original position order.
    x=x.cpu().float().numpy();den=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(x).all()and den.min()>0
    x=x/den;dist=1-np.clip(x@x.T,-1,1);np.fill_diagonal(dist,0)
    first=np.partition(dist,1,axis=1)[:,1].argmax()
    z=np.full(len(x),np.inf);order=[]
    for _ in range(len(x)):
        j=first if not order else z.argmax()
        order.append(int(j));z=np.minimum(z,dist[:,j]);z[j]=-np.inf
    assert len(set(order))==len(x)
    return order
def code_page(page,write_dir=None):
    n=page.n;dev=page.bank[0][0].device
    rowprice=H*D*4
    rate={str(b):2*codec.rate(D,H,n,b) for b in [2,3]}
    lo,rem=divmod(rate['3'],rowprice);hi=lo+int(rem!=0)
    assert 0<lo<=hi<n
    rate.update(F=n*rowprice,lo=lo*rowprice,hi=hi*rowprice)
    order=maxmin(page.emb)
    masks={}
    for mode,k in [('lo',lo),('hi',hi)]:
        ix=torch.tensor(order[:k],device=dev)
        mask=torch.full((n,),-torch.inf,dtype=DT,device=dev);mask[ix]=0
        masks[mode]=mask
    for mode in ['2','3','F']:masks[mode]=torch.zeros(n,dtype=DT,device=dev)
    page.masks=masks;page.data=[];checks=[];spent=0;h=hashlib.sha256()
    for i,(k,v)in enumerate(page.bank):
        pair=[t[:,:,page.s:page.cut]for t in (k,v)]
        block={'F':pair,'lo':pair,'hi':pair,'2':[],'3':[]}
        for side,x in enumerate(pair):
            assert tuple(x.shape)==(1,H,n,D)
            state=codec.prepare(x,i,side)
            for b in (2,3):
                payload=codec.encode(state,i,side,b,blob=True)
                assert len(payload)==codec.rate(D,H,n,b)
                if write_dir is not None:
                    dest=Path(write_dir)/f'{i}_{side}_{b}.bin'
                    with dest.open('xb')as f:f.write(payload)
                    raw=dest.read_bytes();assert raw==payload
                else:raw=payload
                spent+=len(raw);h.update(raw)
                decoded=codec.decode(raw,i,side,b,H,n,D,dev)
                checks.append((decoded==codec.encode(state,i,side,b)).all() & torch.isfinite(decoded).all())
                block[str(b)].append(decoded)
        page.data.append(block)
    assert torch.stack(checks).all().item()
    assert spent==L*(rate['2']+rate['3'])
    return dict(n=n,lo=lo,hi=hi,tariff=rate,total={k:sum(rate[u]for u in a) for k,a in LAY.items()},
      codes_sha=h.hexdigest(),code_bytes=spent,physical_sample=write_dir is not None,
      order=order,order_sha=sha(np.asarray(order,dtype='<i4').tobytes()),verified=len(checks))
def visual_read(q,k,v,vismask,scale):
    # [B,H,G,D] query, [B,H,N,D] visual rows, masks are original-position masks.
    scores=(q.float()@k.float().transpose(-1,-2))*scale+vismask[:,None,None,:].float()
    return scores.softmax(-1)@v.float(),scores.logsumexp(-1,keepdim=True)
def unit_sham(delta):
    x=delta.reshape(*delta.shape[:-1],-1,2)
    return torch.stack([-x[...,1],x[...,0]],dim=-1).flatten(-2)
def intervene(q,K,V,mask,y,s,cut,scale,arms,stats):
    lookup={name:i for i,(name,*_)in enumerate(arms)}
    dev=q.device;B,QH,T,D0=q.shape;g=QH//H
    query=q[:,:,-1].reshape(B,H,g,D0)
    k=K[:,:,s:cut];v=V[:,:,s:cut]
    ktxt=torch.cat((K[:,:,:s],K[:,:,cut:]),2)
    vtxt=torch.cat((V[:,:,:s],V[:,:,cut:]),2)
    m,logm=visual_read(query,k,v,mask,scale)
    xt=(query.float()@ktxt.float().transpose(-1,-2))*scale
    t=xt.softmax(-1)@vtxt.float()
    alpha=(logm-xt.logsumexp(-1,keepdim=True)).sigmoid()
    recomposed=alpha*m+(1-alpha)*t
    orig=y[:,-1].float().reshape_as(m)
    donor=torch.tensor([lookup[x[3]]for x in arms],device=dev)
    full=lookup['full'];qf=query[full:full+1].expand_as(query)
    mfq,_=visual_read(qf,k,v,mask,scale)
    qdonor=query.index_select(0,donor)
    mnew,_=visual_read(qdonor,k,v,mask,scale)
    qwrong=query.float()+unit_sham(qdonor.float()-query.float())
    wrong,_=visual_read(qwrong,k,v,mask,scale)
    mfkv,_=visual_read(query,k[full:full+1],v[full:full+1],mask[full:full+1],scale)
    delta=[]
    for a,(_,_,op,_)in enumerate(arms):
        if op in ('fixQ','lock','self'):u=alpha[a]*(mnew[a]-m[a])
        elif op=='fixKV':u=alpha[a]*(mfkv[a]-m[a])
        elif op=='both':u=alpha[a]*(m[full]-m[a])
        elif op in ('sham','wrong'):u=alpha[a]*(wrong[a]-m[a])
        elif op in ('alpha','mass'):u=(alpha[donor[a]]-alpha[a])*(m[a]-t[a])
        else:u=torch.zeros_like(m[a])
        delta.append(u)
    d=torch.stack(delta)
    patched=y.clone();patched[:,-1]=(orig+d).reshape(B,QH,D0).to(y.dtype)
    # Identical target K/V or downstream-only modifications cannot change the entry query.
    for i,(_,layout_name,_,_)in enumerate(arms):
        if layout_name in lookup:assert torch.equal(query[i],query[lookup[layout_name]])
    for a,b in [('u33','after'),('grid00','grid01'),('grid10','grid11'),('u33','q3F'),('full','upF')]:
        if a in lookup and b in lookup:assert torch.equal(query[lookup[a]],query[lookup[b]]),(a,b)
    for name in ('u33_self','u33_noop','lock00','wrong00','mass00'):
        if name in lookup:
            i=lookup[name];assert torch.equal(patched[i],y[i]),name
    if stats is not None:
        diff=mfq-m[full];res=m-mfq;total=m-m[full]
        def norm2(z):return z.double().square().sum((1,2,3))
        Dv=norm2(diff);Qv=norm2(res);Tv=norm2(total)
        cross=2*(diff.double()*res.double()).sum((1,2,3))
        D2=norm2(m-mfkv);Q2=norm2(mfkv-m[full]);C2=Tv-D2-Q2
        assert torch.allclose(Tv,Dv+Qv+cross,atol=1e-4,rtol=2e-5)
        js=dict(alpha=alpha.mean((1,2,3)),q_delta2=norm2(query.float()-qf.float()),patched2=norm2(d),
                D=Dv,Q=Qv,T=Tv,cross=cross,D_reverse=D2,Q_reverse=Q2,cross_reverse=C2,
                recon_max=(orig-recomposed).abs().flatten(1).max(1).values)
        vals=torch.stack(list(js.values())).T.cpu().tolist()
        stats['head']={arm[0]:dict(zip(js,row)) for arm,row in zip(arms,vals)}
        stats['qhash']={name:tensor_id(query[lookup[name]])for name in ['full','u33','grid00','grid10','after']if name in lookup}
    return patched

