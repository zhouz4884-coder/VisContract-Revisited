"""Synthetic CPU audit for the R11 geometry and mask paths.
No model, scoring, text record or historical result is loaded. Torch CPU substitution
changes literal CUDA device selectors, and injects a small local synthetic codebook.
The real calibrator and codec math, packers, read shifts and masks are unchanged.
"""
from pathlib import Path
import ast, math, torch, numpy as np, sys, io, json, hashlib, struct, tempfile, functools
from collections import defaultdict
from types import SimpleNamespace as Box

HERE=Path(__file__).resolve().parent

def sha(b):return hashlib.sha256(b).hexdigest()

def funcs(f,names,env):
    p=HERE/f
    expected=Path(__file__).resolve().parents[2]/'R10'/p.name if f.startswith('../../R10/') else HERE/p.name
    if f=='../kit/r11_reference.py':expected=HERE.parent/'kit'/'r11_reference.py'
    assert p.resolve(strict=True)==expected and p.is_file()and not p.is_symlink()
    buf=p.read_bytes()
    src=buf.decode('utf-8').replace("device='cuda'","device='cpu'")
    items=[n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef)and n.name in names]
    assert len(items)==len(names)
    exec(compile(ast.Module(body=items,type_ignores=[]),str(p),'exec'),env)
    return Box(**{n:env[n]for n in names},source=sha(buf))

def direct_mask():
    def native(mod,q,K,V,mask,**kw):
        h=q.size(1)//K.size(1);scores=q.float()@K.float().repeat_interleave(h,dim=1).transpose(-1,-2)
        logits=scores*kw['scaling']+(mask.float()if mask is not None else 0)
        values=V.float().repeat_interleave(h,dim=1)
        out=(logits.softmax(-1)@values).transpose(1,2)
        captured.append((mask,out))
        return out.to(q.dtype),None
    fn=funcs('read11.py',['field','shifts','apply'],dict(torch=torch,np=np))
    errors=[];case=0;captured=[];ratios=[];mask_errors=[];rawmax=[];oracle_fp64=[];scalar_ratio=[];exact64=[];same_fp32=[];reduced=[]
    for D,h,H in [(128,4,28),(256,2,8),(512,1,8),(512,2,8)]:
        B=6;T=5;s=3;n=73
        q,K,V=[torch.randn(*shape).bfloat16()for shape in [(B,H,T,D),(B,h,n+s+T,D),(B,h,n+s+T,D)]]
        mask=torch.zeros(B,1,T,s+n+T,dtype=q.dtype)
        mask[...,s+n:]+=torch.full((T,T),-torch.inf).triu_(1)
        mask[:2,:,:,s+n:s+n+2]=-torch.inf
        cache=[(torch.randn(1,h,s+n,D).bfloat16(),torch.randn(1,h,s+n,D).bfloat16())]
        p=Box(model=Box(rule={'owner':[0,0],'full':[0,1]}),full=cache,s=s,start=n+s)
        plans=[(cache,[[b,1]],name)for b,name in [(1,'0'),(1,'C'),(1,'AVG1'),(2,'C'),(1,'-C'),(1,'ORACLE')]]
        fold={'C':{str(i):list(np.linspace(-2+i,1+i,h))for i in range(2)},'AVG1':-.123}
        cn=fn.field(Box(),p,fold,plans)
        # force visual memory equal across branch tables except shape-specific K
        for r in [0,1]:
            for step in [False,True]:
                qt=q if not step else q[:1,:,:1]
                sk=K if not step else K[:1]
                sv=V if not step else V[:1]
                sm=mask if not step else torch.zeros(1,1,1,K.size(2),dtype=q.dtype)
                if step:
                    cn=fn.field(Box(),p,fold,plans[1:2])
                scale=D**-.5 if D==128 else 1.
                captured.clear()
                y,_=fn.apply(cn,native,None,r,qt,sk,sv,sm,dict(scaling=scale),step)
                deployed,output=captured[0]
                assert torch.equal(sm.expand_as(deployed)[...,:s],deployed[...,:s]) and torch.equal(sm.expand_as(deployed)[...,s+n:],deployed[...,s+n:])
                assert (deployed[...,s:s+n]==deployed[...,s:s+1]).all() and not sm[...,s:s+n].abs().max()
                for i in range(y.size(0)):
                    for j in range(H):
                        key=j//(H//h)
                        for token in range(qt.size(2)):
                            def probs(k):return qt[i,j,token].float()@k.float().T*scale
                            xs=probs(sk[i,key])+sm[i,0,token].float()
                            bias=[0,fold['C'][str(r)][key],-.123,0,-fold['C'][str(r)][key],None][1 if step else i]
                            if bias is None:
                                full=probs(cache[0][0][0,key,s:])
                                bias=full.logsumexp(0)-xs[s:n+s].logsumexp(0)
                            expected=torch.as_tensor(bias).bfloat16().float()
                            mismatch=float(abs(expected-deployed[i,j,token,s].float()))
                            if step or i!=5:assert mismatch==0.
                            mask_errors.append(mismatch)
                            if not step and i==5:
                                xx=qt[i,j,token].double()*scale
                                full=xx@cache[0][0][0,key,s:].double().T
                                prior=xx@sk[i,key,s:s+n].double().T
                                oracle_fp64.append(float(abs(full.logsumexp(0)-prior.logsumexp(0)-deployed[i,j,token,s].double())))
                            xs[s:n+s]+=expected
                            yr=(xs.softmax(0)@sv[i,key].float()).bfloat16()
                            errors.append(float((yr.float()-y[i,token,j].float()).abs().amax()))
                            reference=xs.double().softmax(0)@sv[i,key].double()
                            dif=abs(output[i,token,j].double()-reference)
                            scalar_ratio.append(float((dif/(1e-5+1e-4*reference.abs())).max()))
                full_k=sk.double().repeat_interleave(H//h,dim=1)
                full_v=sv.double().repeat_interleave(H//h,dim=1)
                raw=torch.einsum('bhtd,bhnd->bhtn',qt.double(),full_k)*scale+deployed.double()
                reference=(raw.softmax(-1)@full_v).transpose(1,2)
                dif=(output.double()-reference).abs()
                rawmax.append(float(dif.max()))
                ratios.append(float((dif/(1e-5+1e-4*reference.abs())).max()))
                raw32=qt.float()@full_k.float().transpose(-1,-2)*scale+deployed.float()
                z32=raw32[...,s:s+n];t32=torch.cat((raw32[...,:s],raw32[...,s+n:]),-1)
                a32=(z32.logsumexp(-1)-t32.logsumexp(-1)).sigmoid().unsqueeze(-1)
                ref32=a32*(z32.softmax(-1)@full_v[:,:,s:s+n].float())+ (1-a32)*(t32.softmax(-1)@torch.cat((full_v[:,:,:s],full_v[:,:,s+n:]),2).float())
                actual=output.transpose(1,2)
                ratio32=(ref32-actual).abs()/(1e-5+1e-4*actual.abs())
                same_fp32.append(float(ratio32.max()))
                reduced.append(dict(dim=D,h=h,heads=H,stage=int(step),reader=r,ratio32=same_fp32[-1],fp32_vs_fp64=ratios[-1]))
                z=raw[...,s:s+n];t=torch.cat((raw[...,:s],raw[...,s+n:]),-1)
                a=(z.logsumexp(-1)-t.logsumexp(-1)).sigmoid().unsqueeze(-1)
                ref_explicit=a*(z.softmax(-1)@full_v[:,:,s:s+n])+ (1-a)*(t.softmax(-1)@torch.cat((full_v[:,:,:s],full_v[:,:,s+n:]),2))
                exact64.append(float((ref_explicit.transpose(1,2)-reference).abs().max()))

                case+=1
                cn=fn.field(Box(),p,fold,plans)
    assert max(exact64)<1e-9 and max(same_fp32)<=1
    return dict(cases=case,heads_positions=len(errors),worst_bf16=max(errors),p99_bf16=float(np.quantile(errors,.99)),
                scalar_oracle_mask_error=max(mask_errors),scalar_uncoupled_reduction_ratio=max(scalar_ratio),fp64_oracle_bias_round_max=max(oracle_fp64),fp32_abs=max(rawmax),fp32_vs_fp64=max(ratios),ratio32=max(same_fp32),fp64_explicit=max(exact64),source=fn.source,cross=reduced)

def projection_and_assembly():
    core=funcs('../../R10/exec10.py',['group_fields'],dict(torch=torch,SimpleNamespace=Box))
    def fake_centroid(k):return np.linspace(-1.1,1.1,2**k,dtype=np.float32)
    bits=Box(codebook=fake_centroid)
    codec=funcs('../../R10/codec10.py',['prep','fields','rot','choose','centers','mult','inflate'],dict(torch=torch,math=math,bits=bits,np=np,functools=functools,DT=torch.bfloat16))
    class Tiny:
        def __init__(self,p,codec_name):
            self.p=p;self.m=p.model;self.codec=codec_name;self.prepared={};self.cache={}
        def col(self,i,side,b,mode):
            k=(i,side,b,mode)
            if k in self.cache:return self.cache[k]
            img=self.p.full[i][side][:,:,self.p.s:]
            if self.codec=='rot':
                state=codec.prep(img,i,side);self.prepared[i,side]=state
                _,u,a,no,ip,_,_=codec.fields(state,i,side,b)
                g,_=codec.choose(a,no,ip,mode,b,img.size(-1))
                t=codec.inflate(state[0],u,g,i,side)
            else:
                # Synthetic nonrotated table, no use of generic score loading paths.
                t=(img.float().clamp(-3,3).mul(2**b).round()/(2**b)).bfloat16()
            ans=torch.cat((self.p.full[i][side][:,:,:self.p.s],t),2);self.cache[k]=ans
            return ans
    m=funcs('geom11.py',['lse','klber','norm','tr','theta','zangle','field','geom_fields','projection','parts','rules','offsets','arow','assemble'],
      dict(torch=torch,math=math,SimpleNamespace=Box,np=np,defaultdict=defaultdict,c=codec,x=core,Path=Path,digest=lambda p:sha(p.read_bytes())))
    cal=funcs('cal11.py',['table'],dict(torch=torch,math=math,np=np,x=core,c=Box(Shelf=Tiny)))
    errs=defaultdict(float)
    def delta(k,x,y):errs[k]=max(errs[k],float(torch.as_tensor(x,dtype=torch.float64).sub(torch.as_tensor(y,dtype=torch.float64)).abs().max()))
    cases=0;nloc=0
    for d,h,H in [(128,4,28),(256,2,8),(512,1,8)]:
        for c in ['rot','rtn']:
            L,s,N,T=7,3,67,3
            own=[0,1,1,1];glob=[0,1]
            rule=dict(owner=own,full=list(range(4)))
            qkv={j:(torch.randn(1,H,L,d)*(d**-.5),torch.randn(1,h,L,d).bfloat16(),torch.randn(1,h,L,d).bfloat16())for j in range(4)}
            pre=[(torch.randn(1,h,N+s,d).bfloat16(),torch.randn(1,h,N+s,d).bfloat16())for i in range(2)]
            p=Box(full=pre,s=s,N=N,delta=-1,model=Box(rule=rule,tag='fake'),src='synthetic')
            sh=Tiny(p,c);fold={'AVG1':.2,'C':{str(r):list(np.linspace(.01+r,-.2,h)) for r in range(4)}}
            ls=['0','C','-C','AVG1','ORACLE','ZERO']+(['IP','CONST12','IP1','CONST1']if c=='rot'else [])
            pl=dict(glob=glob,layouts={'12':[[1,2],[1,2]],'21':[[2,1],[2,1]],'mixed':[[2,2],[1,1]]},reads={n:ls for n in ['12','21','mixed']})
            u=cal.table(p,qkv,T,c)
            with tempfile.TemporaryDirectory(dir=HERE/'tests')as root:
                ans=m.assemble(p,qkv,T,sh,pl,dict(loo=[fold],all=fold),0,0,Path(root)/'x',True)
                arr=np.load(Path(root)/'x.npz')['a'];inds=ans['idx'];keys=ans['keys']
            for i in rule['full']:
                src=own[i];v=qkv[i];x=m.geom_fields(p,qkv,i,T)
                delta('cal_bf',x.raw,torch.tensor(u[i]['bf'],dtype=torch.float64))
                data={};x_expected=[]
                for head in range(H):
                    kh=head//(H//h)
                    for j in range(T):
                        K,V=p.full[src];t=L-T+j
                        q=v[0][0,head,t]
                        k=torch.cat((K[0,kh,:s],v[1][0,kh,:t+1]),0).float()
                        tv=torch.cat((V[0,kh,:s],v[2][0,kh,:t+1]),0).double()
                        tl=k@q
                        z=(K[0,kh,s:].float()@q).double()
                        mm=z.softmax(0)@V[0,kh,s:].double()
                        txt=tl.double().softmax(0)@tv
                        ell=z.logsumexp(0)-tl.double().logsumexp(0)
                        alpha=ell.sigmoid()
                        id2=(kh,(head%(H//h))*T+j)
                        for n,q0,q1 in [('ell',ell,x.raw[id2]),('m',mm,x.m[id2]),('text',txt,x.t[id2])]:delta(n,q0,q1)
                        z1=(sh.col(src,0,1,'LS')[0,kh,s:].float()@q).double()
                        a1=(z1.logsumexp(0)-tl.double().logsumexp(0))
                        delta('cal_raw',a1,u[i]['raw'][kh][id2[1]])
                        mhat=z1.softmax(0)@sh.col(src,1,2,'LS')[0,kh,s:].double()
                        correction=torch.as_tensor(fold['C'][str(i)][kh]).bfloat16().double()
                        uc=(a1+correction).sigmoid()
                        cell=arr[inds['12']['C'][i],head,j]
                        zref=alpha*(mm-txt);dvec=mhat-txt
                        err=(zref-uc*dvec).square().sum()
                        a_star=(zref@dvec/dvec.square().sum()).clamp(0,1)
                        delta('E_read',err,cell[keys.index('E_read')])
                        delta('astar',a_star,cell[keys.index('astar')])
                        delta('delta_net',a1+correction-ell,cell[keys.index('delta_net')])
                        if src==1:
                            arg=arr[inds['mixed']['C'][i],head,j]
                            delta('terminal_shift',correction,arg[keys.index('shift_applied')])
                        nloc+=1
            for n in ['12','21']:
                for k in ['0','C']:
                    found=ans['risk'][n][k]
                    delta('assembly mean',found['E'],arr[inds[n][k],:,:,keys.index('E_read')].mean())
                    delta('assembly lower',found['E_star'],arr[inds[n][k],:,:,keys.index('E_star')].mean())
                    target=0.;orig=0.
                    for si in glob:
                        x1=sh.col(si,0,pl['layouts'][n][si][0],'LS')[0,:,s:].double()
                        old=p.full[si][0][0,:,s:].double()
                        target+=(x1-old).square().sum();orig+=old.square().sum()
                    delta('mse_no_reuse_double',target/orig,found['mse'])
            cases+=1
    return dict(cases=cases,observations=nloc,max_errors=dict(errs),hashes=dict(exec10=core.source,codec10=codec.source,geom11=m.source,cal11=cal.source))


def fitting():
    kit=HERE.parent/'kit/r11_reference.py'
    ref=funcs('../kit/r11_reference.py',['sig','bern','fit_shift'],dict(np=np))
    mod=funcs('fit11.py',['solve'],dict(np=np,torch=torch,fit_shift=ref.fit_shift,sig=ref.sig))
    rng=np.random.default_rng(6122911)
    pages=[]
    for j in range(12):
        n=(1+j%4)*7
        z={}
        for reader in ['0','5','11']:
            a=rng.normal(size=(4,n));b=a+rng.normal(size=a.shape)*.2+(-1)**j*(j+1)/6.
            b[1]=a[1];b[2]=a[2]+10.;b[3]=a[3]-10.
            z[reader]=dict(bf=a.tolist(),raw=b.tolist(),h=rng.random(a.shape).tolist())
        pages.append({'rtn':z})
    fit=mod.solve(pages,'rtn');assert fit['table_bytes']==3*4*4
    errors=[];edges=0;zero=0
    for f in fit['loo']+[fit['all']]:
        for k,vals in f['C'].items():
            assert vals[1:]==[0.,-8.,8.]
            edges+=2;zero+=1
            vv=[]
            for j,u in enumerate(pages):
                if j==f['drop']:continue
                v=u['rtn'][k];a=np.asarray(v['bf'][0]);b=np.asarray(v['raw'][0])
                vv.append(np.mean(1/(1+np.exp(-(b+vals[0])))-1/(1+np.exp(-a))))
            errors.append(abs(float(np.mean(vv))))
    altered=json.loads(json.dumps(pages))
    for i in altered[0]['rtn'].values():i['raw'][0]=[v+1000 for v in i['raw'][0]]
    again=mod.solve(altered,'rtn')
    assert fit['loo'][0]==again['loo'][0]and fit['all']!=again['all']
    assert max(errors)<2e-8
    return dict(source=mod.source,reference=ref.source,score_weight='page equal',T='1-4',boundaries=edges,zero=zero,max_gradient_after_fp32=max(errors),heldout_independence=True)

def run():
    torch.set_num_threads(1);torch.manual_seed(6122911)
    a=direct_mask();b=projection_and_assembly()
    assert b['max_errors']['cal_bf']==0 and b['max_errors']['terminal_shift']==0
    assert b['max_errors']['mse_no_reuse_double']<1e-7 and b['max_errors']['assembly mean']<1e-6
    return dict(synthetic_only=True,mask=a,geometry=b,fit=fitting())
if __name__=='__main__':print(json.dumps(run(),indent=2))

