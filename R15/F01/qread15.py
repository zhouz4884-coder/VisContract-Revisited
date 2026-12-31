"""R15 Qwen CAL selection and single-carrier attention interventions.

Only the offline calibrator sees references. The reader consumes native K/V,
current queries and masks, shared calibration constants, and (dKN only) the
row-normalized current K1 archive codes. No labels or high precision donors.
"""
from pathlib import Path
import hashlib, json, math, os, sys, time
import torch
from torch.nn.functional import pad
from calc14 import applyX, feat, headproj
from xi15 import require,digest,write,load,read,equal_point

ROOT=Path(__file__).resolve().parent
NAMES=('raw','half','full')
MEASURES=('R','RV','RAV','KLpos')
PROJ=('actual','unit')
TIE=1e-9

def features(raw,rule,fit,device='cuda'):
    """Extract only normalized K1 signal, not signs of decoded K."""
    import view14
    device=torch.device(device)
    cols=view14.inspect_archive(raw,rule,'12')
    return {o:view14.source(raw,o,rule,device,'12',fit,columns=cols,views=False,tag='Q')['XK'] for o in set(rule['owner'])}

def kn(z,beta,xk,theta):
    return (beta*z+theta[0]*feat(z,xk)+theta[1]*feat(z,None)).softmax(-1)

class Reader:
    def __init__(self,s,N,action,data,view='actual',device='cuda',xk=None,native_fn=None):
        if native_fn is None:
            from base13b import r
            native_fn=r.mech.base_apply
        require(action in (*NAMES,'equal','head','dKN'),'unknown read')
        require(view in PROJ and (view=='actual' or action in NAMES),'only three arms in unit view')
        require(data['model']=='Q' and s>=0 and N>=1,'carrier')
        self.native=native_fn
        self.view,self.s,self.e,self.action=view,s,s+N,action
        self.beta=torch.as_tensor(data['beta'],dtype=torch.float64,device=device)
        self.owner=list(data['owner'])
        self.coef=torch.as_tensor(data['thetaKN'],dtype=torch.float64,device=device) if action=='dKN' else None
        self.head=torch.as_tensor(data['head'][view],dtype=torch.float64,device=device) if action=='head' else None
        self.xk=xk if action=='dKN' else None
        self.mix=dict(raw=0.,half=.5,full=1.,equal=float(data['t_equal'])).get(action)
        require(self.beta.ndim==2 and self.beta.shape[0]==len(self.owner),'beta shape')
        require(0<data['t_equal']<1 and ((self.beta>=.5)&(self.beta<=2)).all(),'temperature')
        if action=='dKN':require(self.xk is not None,'missing normalized K1 codes')
        self.counts=[0]*len(self.owner)
        self.nrows=0
        self.nprefill=0
        self.delta=None

    def __call__(self,cn,orig,mod,i,q,K,V,mask,kw,omit):
        # R11/R12 unpadded first prompt and incremental decode. Preserve the native
        # baseline, including omit-dependent Qwen SDPA, then apply the one delta.
        require(i<len(self.owner) and q.shape[0]==1 and K.shape==V.shape and K.size(0)==1,'one carrier only')
        require(q.dtype==K.dtype==V.dtype==torch.bfloat16,'native precision')
        require(not kw.get('softcap') and not kw.get('dropout',0.),'unsupported score nonlinearity')
        scale=float(kw['scaling'])
        require(abs(scale-q.size(-1)**(-.5))<1e-12,'scaling must occur exactly once')
        s,e=self.s,self.e
        H,L,d=q.shape[1:];h=K.size(1)
        require(H==self.beta.size(1) and H%h==0 and K.size(2)>e,'GQA, interval or token count')
        require(mask is not None and mask.ndim==4 and mask.size(-1)==K.size(2) and mask.size(-2)==L and mask.dtype!=torch.bool,'mask')
        if hasattr(cn,'cut'):require(cn.cut==e and cn.s==s,'runtime source range mismatch')
        self.counts[i]+=1
        self.nrows+=L
        self.nprefill+=int(L>1)
        y,w=self.native(cn,orig,mod,i,q,K,V,mask,kw,omit)
        require(y.shape==(1,L,H,d) and y.dtype==q.dtype,'native output shape')
        if self.action=='raw':return y,w

        k=K[0,:,s:e].double()
        v=V[0,:,s:e].double()
        kt=torch.cat((K[0,:,:s],K[0,:,e:]),dim=1).double()
        beta=self.beta[i,:,None]
        blocks=[]
        for j in range(0,L,32):
            sl=slice(j,min(L,j+32))
            x=q[0,:,sl].transpose(0,1).double()
            z=applyX(x,k.transpose(-1,-2))*scale
            tz=applyX(x,kt.transpose(-1,-2))*scale
            m=mask[0,:,sl].transpose(0,1).double()
            tz+=torch.cat((m[...,:s],m[...,e:]),-1)
            # The fixed visual prefix must be entirely visible, as in R14.
            invalid=(m[...,s:e]!=0).any()
            alpha=(z.logsumexp(-1)-tz.logsumexp(-1)).sigmoid()
            p0=z.softmax(-1)
            if self.action=='dKN':
                xk=self.xk[self.owner[i]]
                require(xk.shape==k.shape and xk.dtype==torch.float64,'code domain or shape')
                p=kn(z,beta,xk,self.coef[i])
            else:
                t=self.head[i,:,None] if self.action=='head' else self.mix
                p=p0+t*((beta*z).softmax(-1)-p0)
            dY=applyX(p-p0,v)*alpha[...,None]
            b=y[0,sl]
            out=(b.double()+dY).to(q.dtype)
            blocks.append(out)
            drift=(p.sum(-1)-1).abs().amax()
            stats=torch.stack([(out!=b).any(-1).sum().double(),
                               invalid.double(),(~torch.isfinite(out)).any().double(),
                               drift,(out.double()-b.double()).abs().amax()])
            if self.delta is None:self.delta=stats
            else:
                self.delta[:3]+=stats[:3]
                self.delta[3:]=torch.maximum(self.delta[3:],stats[3:])
        return torch.cat(blocks,dim=0).unsqueeze(0).contiguous(),w

    def audit(self):
        c=[0.]*5 if self.delta is None else self.delta.tolist()
        require(self.nrows>0 and min(self.counts)==max(self.counts)>0,'missing layer or no calls')
        require(c[1]==c[2]==0 and c[3]<1e-9,'invalid mask, nonfinite or mass drift')
        return dict(action=self.action,view=self.view,calls=self.counts[0],layers=len(self.counts),
                    rows=self.nrows,prefill_layer_calls=self.nprefill,changed_heads=int(c[0]),
                    max_drift=c[3],max_component=c[4],nonidentity_betas=int((self.beta!=1.).sum()))

def make(s,N,action,data,view='actual',device='cuda',xk=None,native_fn=None):
    return Reader(s,N,action,data,view,device,xk,native_fn)

def calibrate_one(z,star,alpha,text,astar,vstar,W,src,beta,t_equal,s):
    """Evaluate specified fold at one archived state. Two backgrounds differ only in V."""
    p0=z.softmax(-1);p1=(z*beta[:,None]).softmax(-1);pf=star.softmax(-1)
    p=torch.stack([p0,.5*(p0+p1),p1,p0+t_equal*(p1-p0)])
    targets=applyX(pf,src)*alpha[:,None]
    Y=applyX(p,src)*alpha[None,:,None]
    R=targets
    RV=vstar*alpha[:,None]
    RAV=(vstar-text)*astar[:,None]+text*alpha[:,None]
    proj=(Y[:,None]-torch.stack([R,RV,RAV])[None]).flatten(-2)@W.T
    loss=proj.square().sum(-1)/s
    kl=((star.log_softmax(-1)[None]-p.clamp_min(1e-300).log())*pf[None]).sum(-1).mean(-1)
    return {k:dict(zip(MEASURES,t))for k,t in zip((*NAMES,'equal'),torch.cat((loss,kl[:,None]),1).tolist())}

@torch.no_grad()
def calibration(device):
    from capture14 import old,raw_cal
    import fit14,view14
    from pack12 import scale as unpack
    start=time.monotonic()
    d=ROOT.parents[1]/'R14/Pilot01'
    tag='Q';lock=digest(d/'implementation.lock.json')
    wpath=d/'private/weights_Q'
    spec=read(wpath/'weights.json')
    rot=old.r.policy(old.tables['Q_rot'])
    rule=spec['rule']
    require(len(rule['owner'])==28 and float(rot[1,2])==1.75 and float(rot[0,1])==1.25,'unexpected fit')
    pages=[]
    for j in range(12):
        old.G.legal(tag,j,True)
        raw,sha=raw_cal(tag,j,'12')
        cols=view14.inspect_archive(raw,rule,'12',sha)
        pub=read(d/'public/capA/Q'/f'{j:02d}.json')
        require(pub['receipt']==sha and pub['N']==cols.N,'capture SHA')
        lo=load(d/'private/capA/Q'/f'{j:02d}.low.pt',pub['files']['low'])
        ref=load(d/'private/capA/Q'/f'{j:02d}.score.pt',pub['files']['score'])
        bundle=read(d/'public/fitA/Q'/f'params_{j}.json')
        require(bundle['fold']==j and bundle['implementation']==lock,'fold binding')
        pages.append((j,raw,sha,cols,lo,ref,bundle['params']))
    history=[]
    for i in range(28):
        ent=read(d/'public/evalA/Q'/f'sites{i:02d}.json')
        require(ent['lock']==lock,'R14 replay mismatch')
        history.append(ent['rows'])
    equal,_=equal_point(sum(history,[]),tag)
    head=[];temp=[];theta=[];scale=[];fit_check=[];fold_rows=[]
    max_err=0.
    arms=(*NAMES,'equal')
    for i,owner in enumerate(rule['owner']):
        W=load(wpath/f'w{i:02d}.pt',spec['weights'][str(i)]['sha']).to(device).double()
        train=[]
        for j,raw,sha,cols,lo,ref,pars in pages:
            row=lo[i];p=pars[i];o=ref[i]
            require(row['owner']==owner and j not in p['train'] and len(p['train'])==11,'LOO mismatch')
            c=view14.source(raw,owner,rule,device,'12',rot,sha,columns=cols,views=False,tag='Q')
            _,buf,h,dhead,b=cols[owner][1]
            unit=unpack(buf,owner,1,1.,h,dhead,b,cols.s,cols.N,'rot',device)[0,:,cols.s:cols.s+cols.N].double()
            z=row['z'].to(device)
            check=applyX(row['q'].to(device).double()*row['scale'],c['K'].double().transpose(-1,-2))
            require((check-z).abs().max()<1e-9 if device.type=='cuda' else (check-z).abs().max()<1.e-2,'K mismatch')
            a=row['alpha'].to(device)
            star=o['zstar'].to(device);pf=star.softmax(-1)
            vals={}
            beta=torch.tensor(p['beta'],dtype=torch.float64,device=device)
            for view,src in [('actual',c['V'].double()),('unit',unit)]:
                vals[view]=calibrate_one(z,star,a,row['text'].to(device),o['astar'].to(device),
                                          o['vstar'].to(device),W,src,beta,equal,p['scale'])
            r=history[i][j]
            require((r['j'],r['layer'],r['physical'])==(j,i,owner),'wrong order')
            for name in NAMES:
                for k,l in [('R','L'),('RV','RV'),('RAV','RAV')]:
                    max_err=max(max_err,abs(vals['actual'][name][k]-r[l][name]))
            train.append((z,pf,a,c['V'].double(),feat(z,c['XK']),feat(z,None),row['text'].to(device)))
            fold_rows.append(dict(j=j,layer=i,fold_scale=p['scale'],**vals))
        N=max(v[0].size(-1)for v in train)
        def align(idx):
            return torch.stack([pad(v[idx],(0,N-v[idx].size(-1)),value=-torch.inf if idx==0 else 0.)for v in train])
        Z=align(0);PF=align(1)
        beta=fit14.beta(Z,PF)
        th,diag=fit14.addr(Z,PF,beta,align(4),align(5)[None])
        gram=[];rhs=[];norm=[];C=[];D=[]
        for z,pf,a,V,gk,gn,text in train:
            p0=z.softmax(-1);d0=(z*beta[:,None]).softmax(-1)-p0
            U=headproj(applyX(d0,V)*a[:,None],W)
            ref=W@(a[:,None]*applyX(pf-p0,V)).flatten()
            norm.append((W@(a[:,None]*(applyX(pf,V)-text)).flatten()).square().sum())
            gram.append(U@U.T);rhs.append(U@ref)
            C.append(U.sum(0)@ref);D.append(U.sum(0).square().sum())
        s=torch.stack(norm).mean().clamp_min(1e-12)
        delta=sum(D)
        fixed=(sum(C)/delta).clamp(0.,1.) if delta>0 else 0.
        hp,hd=fit14.head(torch.stack(gram).mean(0)/s,torch.stack(rhs).mean(0)/s,fixed)
        require(diag['projected_grad_inf']<1.e-7 and hd['projected_grad_inf']<1.e-7,'fit failed')
        head.append(hp.tolist());temp.append(beta.tolist());theta.append(th[0].tolist());scale.append(float(s))
        fit_check.append(dict(addr=diag,head=hd,b=float(fixed)))
        print('Q calibration',i,round(time.monotonic()-start,2),flush=True)
        del train
    require(max_err<1.e-8 if device.type=='cuda' else max_err<1.e-4,'reference mismatch')
    table={};choice={}
    for view in PROJ:
        table[view]={}
        choice[view]={}
        for metric in MEASURES:
            if view=='unit' and metric=='KLpos':
                for r in fold_rows:
                    for arm in arms:require(r['actual'][arm][metric]==r['unit'][arm][metric],'KL changed')
            means={n:math.fsum(r[view][n][metric] for r in fold_rows)/len(fold_rows)for n in arms}
            winner=min(means[n]for n in NAMES)
            choice[view][metric]=next(n for n in NAMES if means[n]<=winner+TIE)
            table[view][metric]=means
    require(abs(table['actual']['R']['equal']-table['actual']['R']['full'])<(1.e-8 if device.type=='cuda' else 1.e-4),'constructed pair')
    return dict(schema='Q15cal-v1',model='Q',source=digest(Path(__file__).resolve()),r14_lock=lock,
                beta=temp,thetaKN=theta,head={'actual':head},scale=scale,t_equal=equal,owner=list(rule['owner']),
                choices=choice,choice=choice,errors=table,rows=fold_rows,diagnostics=fit_check,
                historical_max_error=max_err,device=device.type,elapsed=time.monotonic()-start,
                scope='Same archived Q low state and fold scale in both V backgrounds; full 12-parent beta used for deployment, head/dKN extras at actual V only.',
                tie=TIE,menu=list(NAMES))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    require(len(sys.argv)in (2,3)and sys.argv[1]=='Q','expected Q cuda|cpu')
    dev=torch.device(sys.argv[2] if len(sys.argv)>2 else 'cuda')
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    result=calibration(dev)
    write(ROOT/'public/Q_cal.json',result)
    print('Q calibrated',result['choice'],result['historical_max_error'])
