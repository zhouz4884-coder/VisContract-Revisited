import sys, os, math, hashlib, json, types, itertools, importlib.util
from pathlib import Path
import numpy as np
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['HF_HUB_OFFLINE']='1'
sys.dont_write_bytecode=True
import torch
torch.set_num_threads(2)
torch.manual_seed(81228)
from types import SimpleNamespace
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
import prior, bits, quant

def only_local(module):
    package=importlib.util.spec_from_file_location("local_readonly_"+module,root/(module+".py"))
    obj=importlib.util.module_from_spec(package)
    package.loader.exec_module(obj)
    return obj
# Replace model-only imports in this isolated process, never patch files or device tensors.
class ReadStub:
    def __init__(self,p,arms):
        self.p=p
        self.arms=arms
    def __call__(self,*args,**kwargs):return None
class CPU:
    def __getattr__(self,name):
        fn=getattr(torch,name)
        if name not in ("tensor","zeros","ones","empty","arange","full"):return fn
        def use_cpu(*args,**kw):
            if kw.get("device")=="cuda":kw["device"]="cpu"
            return fn(*args,**kw)
        return use_cpu
stub=types.ModuleType("engine4")
stub.Read=ReadStub
stub.Model=stub.ORIG=stub.digest=stub.write=stub.key_id=stub.Prefix=None
stub.DT=torch.bfloat16
sys.modules['engine4']=stub
sys.modules['visual']=types.ModuleType("visual")
sys.modules['dialog_io']=types.ModuleType("dialog_io")
train=only_local("train8")
train.torch=CPU()  # score mask creation only
bt=only_local("batch8")
bt.torch=CPU()     # padding, positions, and masks
sys.modules['batch8']=bt
archive=only_local('archive')

def hash_file(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def independent_read(buf,b,h,n,d,owner,side):
    # Independent bit order oracle: plane i, then little-endian bit j%8 in its byte.
    nc=h*d*2
    ng=h*n*2
    mu=torch.frombuffer(bytearray(buf[:nc]),dtype=torch.bfloat16).reshape(h,1,d)
    gain=torch.frombuffer(bytearray(buf[nc:nc+ng]),dtype=torch.float16).reshape(h,n,1)
    m=h*n*d
    payload=np.frombuffer(buf[nc+ng:],dtype=np.uint8)
    assert len(payload)*8==m*b
    ids=np.zeros(m,dtype=np.uint8)
    for plane in range(b):
        indices=np.arange(m)+plane*m
        ids|=((payload[indices//8]>>(indices%8))&1).astype(np.uint8)<<plane
    hcode=torch.from_numpy(bits.codebook(b)[ids.reshape(h,n,d)])
    return ((hcode*gain.float())@quant.rotation(d,owner,side,torch.device('cpu')).T+mu.float()).bfloat16()[None]
def roundtrip():
    rng=torch.Generator().manual_seed(743)
    runs=0
    maxerr={}
    for d,h,n in [(256,2,256),(256,1,259),(512,1,279),(512,2,266)]:
        for side in (0,1):
            x=torch.randn((1,h,n,d),generator=rng).to(torch.bfloat16)
            x[:,0,:,0]=1.
            state=quant.prepare(x,3,side)
            mu,v,t=state
            R=quant.rotation(d,3,side,torch.device('cpu'))
            maxerr["orthogonality"+str(d)]=float((R.double()@R.double().T-torch.eye(d)).abs().max())
            for k in range(2,7):
                y=quant.encode(state,3,side,k)
                raw=quant.encode(state,3,side,k,True)
                assert len(raw)==h*(2*d+2*n+n*d*k//8)
                assert torch.equal(independent_read(raw,k,h,n,d,3,side),y)
                assert torch.equal(quant.decode(raw,3,side,k,h,n,d,'cpu'),y)
                assert torch.isfinite(y).all()
                maxerr[k]=max(maxerr.get(k,0.),float((y.float()-x.float()).square().mean()))
                runs+=1
    print("ROUND_TRIP",runs,"random standard normal max MSE per width and orthogonal defect",maxerr)
    for k in range(2,7):
        code=bits.codebook(k).astype('float64')
        edge=(code[1:]+code[:-1])/2
        pdf=np.r_[0,np.exp(-edge**2/2)/np.sqrt(2*np.pi),0]
        cdf=np.array([0]+[math.erfc(-q/math.sqrt(2))/2 for q in edge]+[1])
        nxt=-np.diff(pdf)/np.diff(cdf)
        assert np.all(np.diff(code)>0)
        print('LLOYD',k,'next-step sup error',float(abs(nxt-code).max()))
    # Constant rows have zero residual. Finite BF16 input need not imply finite FP16 gain.
    c=torch.full((1,1,16,256),1.75,dtype=torch.bfloat16)
    assert torch.equal(quant.encode(quant.prepare(c,0,0),0,0,2),c)
    z=torch.randn(1,1,16,256,generator=rng).mul_(1e6).bfloat16()
    print('STRESS large synthetic signal finite?',bool(torch.isfinite(quant.encode(quant.prepare(z,0,0),0,0,2)).all()))
def dp_check():
    rng=np.random.default_rng(81228)
    for rep in range(30):
        w=[1,1,2] if rep%2 else [2,1,2]
        price={'price':w}
        cost=rng.integers(0,500,size=(3,25))
        plan=bits.solve(price,cost)
        answer=sum(cost[i,bits.OPTIONS.index(tuple(v))]for i,v in enumerate(plan))
        exact=min(sum(cost[i,opt]for i,opt in enumerate(actions))
              for actions in itertools.product(range(25),repeat=3)
              if sum(w[i]*sum(bits.OPTIONS[opt])for i,opt in enumerate(actions))==6*sum(w))
        assert exact==answer
    # Analytic cap challenge: legal costs, exact vs <=.
    arr=np.array([[(k+v-4)**2 for k,v in bits.OPTIONS]],float)
    act=bits.solve({'price':[1]},arr)
    assert sum(act[0])==6 and arr.min()==0 and arr[0,bits.OPTIONS.index(tuple(act[0]))]==4
    print('DP 30 integer brute force checks. Counterexample exact loss=4, <= loss=0')
def archive_check():
    import struct
    gen=torch.Generator().manual_seed(141)
    rng=np.random.default_rng(81228)
    for tag,n in [('N',256),('M',256),('B',280),('E',280)]:
        rule=prior.plan(tag)
        L,H=rule['n'],rule['heads']
        S=len(rule['price'])
        D=[p//(4*H) for p in rule['price']]
        P=sum(rule['price'])
        s=6  # synthetic nonvisual prefix length, never inferred from real samples
        model=SimpleNamespace(rule=rule,L=L)
        owners=[tuple(torch.randn(1,H,n+s,d,generator=gen).bfloat16()for _ in range(2))for d in D]
        p=SimpleNamespace(model=model,end=s+n,n=n,idx=torch.arange(s,s+n),start=s+n,position_rank=2,
                          blocks=[owners[k]for k in rule['owner']])
        cal=[dict(metric=rng.random((L,26)).tolist()) for j in range(12)]
        pr=dict(policy=dict(measures={name:rng.random(S).tolist()for name in ('joint','read','writer')}))
        pol=bits.assign(rule,pr,cal)
        plans=archive.configs(rule,n,pr,pol)
        assert len(plans)==15
        budget=3*n*P//16 + P + 4*H*n*S
        header=4*(8+L+5*S)
        memo={}
        order=rng.permutation(n)
        for key,layout in plans.items():
            blob,fee=archive.encode(p,order,layout,memo)
            goal=budget if key.startswith('q') else P*(n if key=='full' else math.ceil(n/5))
            assert fee==goal and len(blob)==goal+header+s*P
            fields=struct.unpack_from('<'+'i'*(header//4),blob)
            assert list(fields[8:8+L])==rule['owner']
            assert list(fields[8+L:])==[u for a,d in zip(layout,D) for u in [H,d,*a]]
        print('ARCHIVE',tag,'N',n,'P',P,'S',S,'codec',budget,'row',P*math.ceil(n/5),'hdr',header,
              'bytes+s6',budget+header+s*P,'bpe',round(16*budget/(P*n),6),
              'matrix MiB',8*sum(d*d for d in D)/2**20)
def trace_check():
    # Run the original per-layer metric on synthetic tensors with a no-op parent Read.
    torch.manual_seed(113)
    d,h,g,t,n,s=256,2,3,3,17,4
    L=8
    q=torch.randn(1,h*g,L,d).bfloat16()
    pk,pv=(torch.randn(1,h,s+n,d).bfloat16() for _ in range(2))
    suffix_k,suffix_v=(torch.randn(1,h,L,d).bfloat16() for _ in range(2))
    mod=object()
    model=SimpleNamespace(rule={'owner':[0]},layers={id(mod):0})
    sel=torch.tensor([0,4,9])
    p=SimpleNamespace(model=model,keep=sel+s,idx=torch.arange(s,s+n),blocks=[(pk,pv)])
    trace=train.Trace(p,t)
    scale=.0625
    trace(mod,q,suffix_k,suffix_v,scaling=scale)
    measured=trace.rows[0].double()
    opts=[(pk[0,:,s:].float(),pv[0,:,s:].float())]+[
        (quant.encode(quant.prepare(pk[:,:,s:],0,0),0,0,k)[0].float(),
         quant.encode(quant.prepare(pv[:,:,s:],0,1),0,1,v)[0].float())for k,v in bits.OPTIONS]
    exact=torch.zeros(26,dtype=torch.float64)
    fullerr=torch.zeros_like(exact)
    for head in range(h*g):
        for z in range(L-t,L):
            a=head//g
            query=q[0,head,z].double()*scale
            textk=torch.cat((pk[0,a,:s],suffix_k[0,a,:z+1]),0).double()
            textv=torch.cat((pv[0,a,:s],suffix_v[0,a,:z+1]),0).double()
            textlog=textk@query
            base=opts[0][0][a].double()@query
            target=base.softmax(0)@opts[0][1][a].double()
            mass=torch.cat((base,textlog),0).softmax(0)[:n].sum()
            dense=torch.cat((base,textlog),0).softmax(0)@torch.cat((opts[0][1][a].double(),textv),0)
            for j,(keys,values) in enumerate(opts):
                keys=keys[a].double()
                values=values[a].double()
                if j==0:keys,values=keys[sel],values[sel]
                scores=keys@query
                y=scores.softmax(0)@values
                exact[j]+=mass**2*(y-target).square().sum()/(h*g*t)
                if not j:scores+=math.log(n/len(sel))
                real=torch.cat((scores,textlog),0).softmax(0)@torch.cat((values,textv),0)
                fullerr[j]+=(real-dense).square().sum()/(h*g*t)
    torch.testing.assert_close(measured,exact,atol=2e-5,rtol=1e-5)
    print('TRACE 26 terms, max discrepancy',float((measured-exact).abs().max()),'full conditional mismatch',float((fullerr-exact).abs().max()))
def counterexamples():
    torch.manual_seed(81228)
    found=False
    for z in range(12):
        n,d=16,256
        x=torch.randn(1,1,n,d).bfloat16()
        y=torch.randn(1,1,n,d).bfloat16()
        ks,vs=[torch.stack([quant.encode(quant.prepare(t,0,side),0,side,b)[0,0].float()for b in range(2,7)])
              for side,t in enumerate((x,y))]
        q=torch.randn(256,d)*4/math.sqrt(d)
        target=(q@x[0,0].float().T).softmax(-1)@y[0,0].float()
        out=(q@ks.transpose(-1,-2)).softmax(-1)[:,None]@vs[None,:]
        losses=(out-target).square().sum(-1).reshape(25,-1).T
        costs=np.array([sum(s)for s in bits.OPTIONS])
        a=losses[:,costs==6].amin(1)
        b=losses[:,costs<=6].amin(1)
        if (a>b+1e-4).any():
            j=int((a-b).argmax())
            print('NONMONOTONE group',z,'query',j,'exact',float(a[j]),'<=',float(b[j]),losses[j,costs<=6].tolist())
            found=True
            break
    print('real codec counterexample found?',found)
    torch.manual_seed(81228)
    x=torch.randn(1,1,16,256).bfloat16()
    _=torch.randn(1,1,16,256)
    q=torch.randn(1,256)/16
    base=(q@x[0,0].float().T).logsumexp(-1)
    # Each V_i = vector of ones, text V = zero, text logit fixed at dense log Z_image.
    vals=torch.ones_like(x)
    qk=quant.encode(quant.prepare(x,0,0),0,0,2)[0,0].float()
    qv=quant.encode(quant.prepare(vals,0,1),0,1,2)
    assert torch.equal(qv,vals)
    mass=float(((q@qk.T).logsumexp(-1)-base).sigmoid())
    print('CONSTANT-V: conditional error 0; full dense alpha 0.5, K2 mass',mass,'full output error squared',256*(mass-.5)**2)
    # Gradient of the conditional (not full) mean vs central difference.
    rng=np.random.default_rng(21)
    k,v,ek,ev=rng.normal(size=(4,14,8))
    q=rng.normal(size=8);scale=.37
    def fun(k,v):
        a=np.exp(k@q*scale)
        return a/a.sum(),(a@v)/a.sum()
    p,m=fun(k,v)
    grad=p@ev+((ek@q*scale*p)@(v-m))
    step=1e-5
    fd=(fun(k+step*ek,v+step*ev)[1]-fun(k-step*ek,v-step*ev)[1])/(2*step)
    np.testing.assert_allclose(grad,fd,atol=1e-8)
    print('GRAD max abs error',abs(grad-fd).max())
def pad_test():
    # Replay with fake language model, native output backend replaced by a literal attention expression.
    torch.manual_seed(419)
    rule=dict(owner=[0])
    obj=object()
    class Model:
        L=1
        layers={id(obj):0}
        def __init__(self):self.rule=rule
    m=Model()
    p=SimpleNamespace(model=m)
    d=256
    def attn(mod,q,k,v,mask,**kw):
        return torch.softmax((q@k.transpose(-1,-2))/16+mask,-1)@v
    bt.ORIG=attn
    x=[torch.randn(2,1,6,d) for _ in range(2)]
    y=[torch.randn(2,1,5,d) for _ in range(3)]
    bias=torch.zeros(2,6)
    bias[0,4:]=-torch.inf
    replay=bt.Replay(m,[x],[bias],6)
    replay.padding=torch.tensor([2,0])
    replay.maxlen=5
    replay.padmask=torch.zeros(2,5)
    replay.padmask[0,:2]=-torch.inf
    for history in [0,5]:
        replay.seen=[]
        replay.history=history
        if history:
            y=[torch.randn(2,1,1,d)]+[torch.cat((v,torch.randn(2,1,1,d)),2)for v in y[1:]]
        output=replay(obj,*y)
        for j,pad in [(0,2),(1,0)]:
            for pos in range(0 if history else pad,y[0].size(2)):
                keys,vals=[torch.cat((x[i][j,0,:4 if j==0 else 6],y[i+1][j,0,pad:history+pos+1]),0)for i in [0,1]]
                manual=((keys@y[0][j,0,pos])/16).softmax(0)@vals
                torch.testing.assert_close(output[j,0,pos],manual,atol=2.e-6,rtol=1.e-6)
    print('PAD prefill and one decode with different image/text lengths passed')
if __name__=='__main__':
    locked=json.loads((root/'confirm_lock.json').read_text('utf-8'))
    for name in ['precision_plan.md','quant.py','train8.py','bits.py','batch8.py','archive.py','engine4.py','visual.py']:
        assert hash_file(root/name)==locked[name]
    for name in ['prior.py','develop.py','position_plan.py','tight_plan.py']:
        print(name,hash_file(root/name))
    print('versions',torch.__version__,np.__version__)
    with torch.inference_mode():
        roundtrip()
        dp_check()
        trace_check()
        pad_test()
        counterexamples()
        archive_check()
    print('PASS CPU SYNTHETIC')

