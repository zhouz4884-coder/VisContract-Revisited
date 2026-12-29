"""Paired, single sequence endpoint and early transport diagnostics. Never changes R8 weights on disk."""
import numpy as np
import sys,json,time,hashlib,torch,copy
from pathlib import Path
import engine4 as e,core9 as c,c9math as h
from tri9 import shaZ
def configure():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    a=c.read('side_split.json')
    assert a['lock']==c.digest('split.json')
    assert not (set(a['parents'])&set(c.SPLIT['parents']))
    c.SPLIT['parents'].update(a['parents']);c.SPLIT['side']=a['side']
def to32(p):
    z=copy.copy(p);f=lambda kv:tuple(x.float()for x in kv)
    z.full=[f(b) for b in p.full];z.kv=lambda i,b:f(p.kv(i,b))
    return z
class Watch(h.Capture):
    def __init__(self,p,bl,rr,lock=None,grad=False,delta=None):
        super().__init__(p,bl,rr,grad=grad,delta=delta)
        self.raw={};self.lock=lock or {};self.yy={}
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.page.model.layers.get(id(mod))
        if i in self.lock:
            val=self.lock[i];assert q.shape==val.shape
            q=val
        y,w=super().__call__(mod,q,k,v,attention_mask,**kw)
        if i in self.watch:
            self.raw[i]=q.detach();self.yy[i]=y.detach()
        return y,w
def jac(p,bl,rr,x,w,z):
    with torch.enable_grad():
        ctrl=Watch(p,bl,rr,grad=True)
        pred=ctrl.run(x,1)
        assert torch.equal(pred,z)
        gg=torch.autograd.grad(pred,tuple(ctrl.leaf[i]for i in rr),grad_outputs=w.to(pred.dtype))
    return ctrl,{k:v.float()for k,v in zip(rr,gg)}
def inner(g,a):
    return float(sum((g[i]*u).sum(dtype=torch.float64) for i,u in a.items()))
def dis(p,ctrl,rr,k0,k1,L):
    dv={};cond={}
    for i in rr:
        q=ctrl.q[i];y=ctrl.yy[i].float()
        m,l=h._visual(q,k0,p.s);m1,l1=h._visual(q,k1,p.s)
        # Use the unmodified native output, avoiding any division by (1-alpha).
        a=ctrl.alpha[i];r=(l1-l).clamp(-70.,70.).expm1()
        den=(1+a*r).clamp_min(1.e-20)
        y0=h._arrange(m,L)
        # alpha1*(m1-m0)+(alpha1-alpha0)*(m0-t); (m0-t)*(1-a)=m0-y
        cond[i]=h._arrange(a*(m1-m),L)
        dv[i]=h._arrange(a*(1+r)/den*(m1-m),L)+h._arrange(a*r/den,L)*(y0-y)
    return dv,cond
def sub(a,b):return {i:a[i]-b[i]for i in a}
def stat(a,b):
    return dict(dot=float((a*b).double().sum()),t2=float(a.double().square().sum()),p2=float(b.double().square().sum()))
def push(p,x,rr,anchor,vkv,H,step):
    out={}
    for sel,lays in [('14',[14]),('19',[19]),('both',[14,19]),('rot',[14,19])]:
        dh={i:H[i].roll(H[i].shape[-1]//2,-1)if sel=='rot'else H[i]for i in lays}
        for eps in step:
            def ctrl(sign):
                response=h.Capture(p,anchor,[24],delta={i:sign*eps*y for i,y in dh.items()})
                response.run(x,1);return response.q[24]
            p1=ctrl(1);p2=ctrl(-1)
            out[sel+'_'+str(eps)]=((p1-p2)/(2*eps),(h._visual(p1,vkv,p.s)[0]-h._visual(p2,vkv,p.s)[0])/(2*eps))
    return out
def mixed(p,x,rr,gg,mode,prec,zf):
    S=14;A,B,C,D=gg
    L=x.size(1);b0=p.layout(A);b1=p.layout(B);b2=p.layout(C)
    z0=h.forward(p,x,1,A);z1=h.forward(p,x,1,B);z2=h.forward(p,x,1,C)
    plus=z1.double()+z2.double()-z0
    w=plus.softmax(-1)-zf.double().softmax(-1)
    c0,g0=jac(p,b0,rr,x,w,z0);c1,g1=jac(p,b1,rr,x,w,z1)

    H=h.local_H(p,L,c0.q,c1.q,c0.alpha,b0[S],b2[S])
    d0,m0=dis(p,c0,rr,b0[S],b2[S],L);d1,m1=dis(p,c1,rr,b0[S],b2[S],L)
    # joint VJP transport equals the sum of a change in query responses and a change in its adjoint
    d01=inner(g0,sub(d1,d0));adj=inner(sub(g1,g0),d1)
    full=inner(g1,d1)-inner(g0,d0)
    assert abs(d01+adj-full)<.0001
    z=[z0,z1,z2];kl0,kl1,kl2,pl=[float(h.loss(zf,v))for v in z+[plus]]
    out=dict(sha=[shaZ(y) for y in z],G=pl-kl1-kl2+kl0,g0=kl1-kl0,CG=pl-kl2,pred={
        'later':inner(g0,{i:H[i]for i in rr[1:]}),'all':inner(g0,H),'mass':inner(g0,sub(m1,m0)),
        'read':d01,'adj':adj,'transport':full},local=[float(H[i].norm()) for i in rr],checks=[max(float(t)for t in u.check.values())for u in (c0,c1)])
    if mode=='predict':return out
    st=[1.]if prec=='native' else [.25,1.]
    predicted=push(p,x,rr,b0,b2[S],H,st)
    bl=[b0,b1,b2,p.layout(D)]
    def get(j,fixearly=False,lock=None):
        y=Watch(p,bl[j],rr,lock)
        if fixearly:
            for i in (14,19):y.p.blocks[i]=b0[S]
        z=y.run(x,1)
        return y,z
    other,z2b=get(2);assert torch.equal(z2,z2b)
    target,z3=get(3)
    cs=[c0,c1,other,target]
    assert all(torch.equal(cs[j].q[14],cs[j-2].q[14]) for j in [2,3])
    def fb(v):return (v[3]-v[2])-(v[1]-v[0])
    dq=fb([a.q[24]for a in cs]);dm=fb([h._visual(a.q[24],b2[S],p.s)[0]for a in cs])
    def describe(dq,dm,v):
        return {name:dict(q=stat(dq,q),m=stat(dm,m),last=stat(dm.reshape(dm.shape[0],-1,L,dm.shape[-1])[:,:,-1],m.reshape_as(dm).reshape(dm.shape[0],-1,L,dm.shape[-1])[:,:,-1]))for name,(q,m)in v.items()}
    out['compare']=describe(dq,dm,predicted)
    out['truth']=shaZ(z3)
    out['controls']={}
    for name in ['raw','early','q','late']:
        vals=[];zm=[]
        for j in range(4):
            if name=='raw':
                y,z=cs[j],(z0,z1,z2,z3)[j]
            else:
                lock={24:cs[j%2].raw[24]}if name=='q'else {}
                if name=='late':
                    y=Watch(p,bl[j],rr);y.p.blocks[29]=b0[S];y.p.blocks[34]=b0[S];z=y.run(x,1)
                    assert torch.equal(y.q[24],cs[j].q[24])
                else:y,z=get(j,name=='early',lock)
                if j<2:assert torch.equal(z,(z0,z1)[j])
                if name in ('early','q'):assert torch.equal(y.q[24],cs[j%2].q[24])
            vals.append(z);zm.append(h._visual(y.q[24],b2[S],p.s)[0])
        u,v,w,t,f=[float(h.loss(zf,z))for z in vals+[vals[1].double()+vals[2].double()-vals[0]]]
        out['controls'][name]=dict(g0=v-u,g1=t-w,R=t-f,G=f-v-w+u,fb=float(fb(zm).norm()))
    return out


@torch.no_grad()
def run(job,split,prec,mode,reference=''):
    configure();d=Path(job);d.mkdir(exist_ok=False)
    assert mode in ('predict','test') and prec in ('native','fp32')
    if mode=='test':
        lock=c.read(Path(reference)/'lock.json')
        assert all(c.digest(Path(reference)/k)==v for k,v in lock['hashes'].items())
    m=e.Model('B');is32=prec=='fp32'
    if is32:
        import archive
        archive.strip(m)
        m.net.cpu()
        torch.cuda.empty_cache()
        m.net.to(device='cuda',dtype=torch.float32)
    c.write(d/'env.json',dict(**c.stamp(m,__file__),side=c.digest('side_split.json'),declaration=c.digest('transport_plan.zh.md'),
        dtype=str(next(m.net.parameters()).dtype),part=split,mode=mode,precision=prec,
        record=c.digest(Path(reference)/'lock.json')if reference else None))
    for j,q in enumerate(c.pages(m,split)):
        t=c.cuda();r=[]
        p=to32(q)if is32 else q
        assert h.readers(p)==(14,[14,19,24,29,34])
        for it,seq in enumerate(p.histories()):
            x=torch.tensor([seq],device='cuda');zf=h.forward(p,x,1)
            a={k:mixed(p,x,h.readers(p)[1],c.TABLES[k],mode,prec,zf)for k in ('N','X')}
            if mode=='test':
                old=c.read(Path(reference)/f'i{j:04d}.json')['turns'][it]
                assert old['z']==shaZ(zf)and old['history']==c.identity(seq)
                for k in a:
                    for key,v in old[k].items():
                        if key!='pred':assert a[k][key]==v,(key,k)
                    # CUDA SDPA backward is not bit deterministic. The original forecast is immutable.
                    replay=a[k]['pred'];saved=old[k]['pred']
                    a[k]['repeated_vjp']=replay
                    a[k]['vjp_change']={n:abs(saved[n]-replay[n])for n in saved}
                    a[k]['pred']=saved
                    assert all(np.isfinite(v) for v in a[k]['vjp_change'].values())
            if split in ('dev','stress')and not is32:
                f=c.read(f'Forecast/i{j+12:04d}.json')['turns'][it]
                assert f['teacher']==shaZ(zf)
                for k in a:
                    assert abs(f['rows'][k]['g1_CG']-a[k]['CG'])<1.e-8
                    if mode=='test':
                        actual=c.read(f'Truth/i{j+12:04d}.json')['turns'][it]['rows'][k]
                        assert abs(actual['R']-a[k]['controls']['raw']['R'])<1.e-8
            r.append(dict(**a,z=shaZ(zf),history=c.identity(seq)))
        elapsed=c.cuda()-t
        c.write(d/f'i{j:04d}.json',dict(id=p.idx,src=p.src,turns=r,elapsed=elapsed,peak=torch.cuda.max_memory_allocated()))
        print(j,p.idx,round(elapsed,2),torch.cuda.max_memory_allocated()>>20,flush=True)
    c.write(d/'lock.json',dict(utc=time.time(),hashes={f.name:c.digest(f)for f in d.glob('*.json')}))
    print('completed',j+1)
if __name__=='__main__':run(*sys.argv[1:])
