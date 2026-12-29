"""Calibration-only C9. Never consumes 11, candidate outcomes, or reference answers."""
from pathlib import Path
import hashlib
import itertools
import time
import sys
import json
import math
from collections import defaultdict
import torch
import numpy as np

import c9math as cm
import c9dp

ROOT = Path(__file__).resolve().parent
AUDIT_PAGES = (0,1,2,3)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,obj):
    with Path(path).open('x',encoding='utf8') as f:
        json.dump(obj,f,allow_nan=False,ensure_ascii=False,separators=(',',':'))


def output(obj):
    if isinstance(obj,torch.Tensor):
        return obj.detach().tolist()
    if isinstance(obj,(tuple,list)):
        return [output(x) for x in obj]
    if isinstance(obj,dict):
        return {k:output(x) for k,x in obj.items()}
    return obj


def check_width(rule):
    base=min(rule['price'])
    assert all(c%base==0 for c in rule['price'])
    return [c//base for c in rule['price']]


def kl_edges(zc,zu,zv,chunk=2):
    """Exact KL geometry. The linear teacher term cancels before any reduction.

    For each position, logsumexp(z_u+z_v-z_c)-lse(z_u)-lse(z_v)+lse(z_c).
    Uses two source actions at a time, never forms a vocabulary Jacobian.
    """
    c,u,v=zc.double(),zu.double(),zv.double()
    v0=v-c
    lc,lu,lv=(z.logsumexp(-1) for z in (c,u,v))
    return torch.cat([(a[:,None]+v0[None]).logsumexp(-1)
                      for a in u.split(chunk,0)]) - lu[:,None]-lv[None]+lc


def full_stats(zF,zc,zu,p,W):
    """Uncentered empirical costs, centered Fisher vectors and projection rows."""
    f,c,z=zF.double(),zc.double(),zu.double()
    d=z-c
    dz=z-f
    cf=dz-(p*dz).sum(-1,keepdim=True)
    dc=d-(p*d).sum(-1,keepdim=True)
    return dict(kl=cm.loss(f,z,per_token=True),
                full=(p*cf.square()).sum(-1).mean(-1)*.5,
                d_energy=(p*dc.square()).sum(-1).mean(-1)*.5,
                D=dc.flatten(1), proj=cm.project(W,d).view(len(z),-1,8))


def h_grid(qopts,alpha,J,rr,variants,s,L,u0,v0):
    """Vectorized Cartesian grid of local recomputations, never joint forwards.

    Returns per-reader projections [R,A,C,P]. Input q already uses real scaling.
    Matrix axes are query action, physical center action, KV head, group*L, D.
    """
    many = len(qopts)
    k,v = [torch.stack([pair[j][0,:,s:].float() for pair in variants]) for j in (0,1)]
    each, hnorm, qnorm = [], [], []
    for i in rr:
        q=torch.stack([z[i] for z in qopts])
        _,hh,gl,d=q.shape
        assert gl%L==0
        # Subtract before projecting to avoid polluting small signed differences.
        logits=q[:,None]@k[None].transpose(-2,-1)
        m=logits.softmax(-1)@v[None]
        du=m-m[u0:u0+1]
        dh=(du-du[:,v0:v0+1])*alpha[i]
        buf=dh.reshape(many,len(variants),hh*gl//L,L,d).transpose(2,3).flatten(2)
        each.append((buf @ J[i].T).double())
        hnorm.append(buf.norm(dim=-1))
        qnorm.append((q-q[u0]).flatten(1).norm(dim=1))
        del logits,m,du,dh,buf
    h=torch.stack(each)
    return h,torch.stack(hnorm),torch.stack(qnorm)


def basis(pf,idx):
    w,meta=cm.bucket(pf,8,info=True)
    rows=[w]
    seeds=[s+idx for s in cm.SEEDS]
    for seed in seeds:rows.append(cm.random_rows(pf,seed))
    return torch.cat(rows),meta,seeds


def rows_only(arr):
    return arr.flatten(1)


def _fc(zF,zc,zu,zv,U,V,W,center_a,ui,vi):
    """Combine exact edges with projected and full Fisher controls."""
    Gtok=kl_edges(zc,zu,zv)
    # Exact source and center baselines. Record the raw floating cancellation.
    anchor_error=torch.maximum(Gtok[ui].abs().max(),Gtok[:,vi].abs().max())
    Gtok[ui]=0.
    Gtok[:,vi]=0.
    P=U['proj'].permute(1,0,2)
    Q=V['proj'].permute(1,0,2)
    cross=2*(P @ Q.transpose(-1,-2))
    I={'G':Gtok.mean(-1),'G_first':Gtok[:,:,0],
       'Pc':cross[0],'Fc':U['D']@V['weighted'].T}
    for k in range(8):I['rnd'+str(k)]=cross[k+1]
    yp=center_a[0]+P[0,:,None,:]+Q[0,None,:,:]
    return I,yp,Gtok,anchor_error


def register(U,I,components,u0,A):
    """Relative to the same anchor at each source. Keep every action."""
    CF=components['CF']; C=components['C']
    costs={'CF':CF.mean(-1),'CF_first':CF[:,0],
           'CC':C['kl'].mean(-1),'CC_first':C['kl'][:,0],
           'F':C['full']}
    for k in range(A.size(0)):
        costs['P' if k==0 else 'rnd'+str(k-1)]=(C['proj'][:,k]+A[k]).square().sum(-1)
    for key, value in costs.items():
        U[key].append(value-value[u0])
    for key, value in components['edges'].items():
        I[key].append(value)


class Meter:
    """Record wall, process CPU and CUDA event spans for non-overlapping stages."""
    def __init__(self,device):
        self.dev=device
        self.rows=defaultdict(list)
        self.calls=defaultdict(int)
        self.start()
    def start(self):
        self.t0=time.perf_counter()
        self.cpu=time.process_time()
        if self.dev.type=='cuda':
            self.begin=torch.cuda.Event(enable_timing=True)
            self.begin.record()
    def mark(self,name,count=0):
        dt=None
        if self.dev.type=='cuda':
            end=torch.cuda.Event(enable_timing=True)
            end.record()
            end.synchronize()
            dt=self.begin.elapsed_time(end)/1000
        self.rows[name].append((time.perf_counter()-self.t0,time.process_time()-self.cpu,dt))
        self.calls[name]+=count
        self.start()
    def total(self):
        return {k:dict(calls=self.calls[k],wall_s=sum(t[0] for t in vals),
                      cpu_s=sum(t[1] for t in vals),
                      cuda_span_s=sum(t[2] for t in vals) if vals[0][2] is not None else None)
                for k,vals in self.rows.items()}


@torch.no_grad()
def page(p,meta,ref,with_audit=True):
    idx=p.idx
    c,menu,S=(meta[k] for k in ('anchor','menu','S'))
    source,rr=cm.readers(p)
    assert source==S and rr==meta['readers']
    ctx=cm._device(p)
    watch=Meter(ctx)
    x,T=cm.teacher(p)
    qid=p.qs[0]['id']
    assert p.src==ref['src'] and qid==ref['qid'] and T==ref['T'] and x.size(1)==ref['length']
    zF=cm.forward(p,x,T,None)
    watch.mark('teacher_forced_and_generation',1)
    xhash=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
    pf=zF.double().softmax(-1)
    rows,metaW,seeds=basis(pf,idx)
    W=rows[:8]
    watch.mark('projection_setup')
    blocks=p.layout(c)
    zc=cm.forward(p,x,T,c)
    watch.mark('anchor',1)
    zj,qc,alpha,J,error=cm.jacobian(p,x,T,blocks,rr,W)
    assert torch.equal(zc,zj), ('anchor VJP mismatch',float((zc-zj).abs().max()))
    watch.mark('vjp8_and_replay',1)
    n=len(c)
    assert len(p.full)==n
    baseix=[[tuple(y) for y in a].index(tuple(b)) for a,b in zip(menu,c)]
    vi=baseix[S]
    variants=[p.kv(S,tuple(action)) for action in menu[S]]
    zlist=[]
    for j,kv in enumerate(variants):
        alt=blocks.copy()
        alt[S]=kv
        zlist.append(zc if j==vi else cm.Capture(p,alt).run(x,T))
    zv=torch.stack(zlist)
    watch.mark('center_columns',len(variants)-1)
    V=full_stats(zF,zc,zv,pf,rows)
    V['weighted']=V['D']*pf.flatten()[None]/T
    a=cm.project(rows,zc.double()-zF).view(-1,8)
    watch.mark('center_geometry')
    assert (V['proj'][vi]==0).all()
    U,I=defaultdict(list),defaultdict(list)
    raw=[]
    audit_raw=None
    for i,actions in enumerate(menu):
        ui=baseix[i]
        variants_i=[p.kv(i,tuple(act)) for act in actions]
        cf=[]
        for kv in variants_i:
            bf=p.full.copy()
            bf[i]=kv
            z=cm.Capture(p,bf).run(x,T)
            cf.append(cm.loss(zF,z,True))
        CF=torch.stack(cf)
        watch.mark('CF_single',len(actions))
        if i!=S:
            zus=[];queries=[]
            for j,kv in enumerate(variants_i):
                alt=blocks.copy()
                alt[i]=kv
                z,q=(zc,qc) if j==ui else cm.response(p,x,T,alt,rr)
                zus.append(z)
                queries.append(q)
            zu=torch.stack(zus)
            watch.mark('CC_single',len(actions)-1)
            C=full_stats(zF,zc,zu,pf,rows)
            edges,yp,Gtok,anchor_error=_fc(zF,zc,zu,zv,C,V,rows,a,ui,vi)
            watch.mark('exact_geometry_and_controls')
            each,hnorm,qnorm=h_grid(queries,alpha,J,rr,variants,p.s,x.size(1),ui,vi)
            h_later=each[1:].sum(0)
            h_all=each.sum(0)
            for key,h in [('R_later',h_later),('R_all',h_all)]:
                edges[key]=((2*yp+h)*h).sum(-1)
            assert not torch.count_nonzero(each[:,ui]) and not torch.count_nonzero(each[:,:,vi])
            watch.mark('H_grid')
            if with_audit and idx in AUDIT_PAGES and i==S-2:
                # Prespecified single source 12: (2,1), S14: (5,5) for B.
                jj=[tuple(x) for x in actions].index((2,1))
                kk=[tuple(x) for x in menu[S]].index((5,5))
                assert jj!=ui and kk!=vi
                H=cm.local_H(p,x.size(1),qc,queries[jj],alpha,blocks[S],variants[kk])
                hl,ha,per=cm.project_H(J,H,rr)
                mismatch=(per-each[:,jj,kk]).abs().max()
                test=cm.predictions(zF,zc,zu[jj],zv[kk],hl,ha,W)
                assert torch.allclose(per,each[:,jj,kk],rtol=3e-3,atol=2e-5),float(mismatch)
                assert abs(test['G']-float(edges['G'][jj,kk]))<1e-9
                extra=cm.audit_h(p,x,T,blocks,zF,zc,zu[jj],zv[kk],rr,H,W,hl,idx)
                audit_raw=dict(source=i,u=actions[jj],v=menu[S][kk],direct=test,grid_diff=mismatch,
                               extra=extra)
                watch.mark('extra_vjp28_and_perturbations',extra['extra_forward'])
            interaction=dict(Gtok=Gtok,anchor_error=anchor_error,per_reader=each,
                             h_later=h_later,h_all=h_all,alpha_H_norm=hnorm,delta_q_norm=qnorm)
        else:
            C=V
            edges={k:None for k in list(I)}
            interaction=None
        register(U,I,dict(CF=CF,C=C,edges=edges),ui,a)
        raw.append(dict(CF_D=CF,CC_D=C['kl'],full_fisher=C['full'],
                        d_energy=C['d_energy'],lost_energy=C['d_energy']-C['proj'][:,0].square().sum(-1),
                        projections=C['proj'],interaction=interaction))
        watch.mark('raw_stats')
    assert len(I) and all(len(x)==n for x in I.values()) and S==n-1
    payload=output(dict(index=idx,src=p.src,qid=qid,T=T,length=x.size(1),N=p.N,xhash=xhash,
                        parent=meta['parents'][idx],top_basis=metaW,seeds=seeds,
                        max_seed_bias=rows.sum((-2,-1)).abs().max(),
                        max_time_bias=rows.sum(-1).abs().max(),anchor_a=a,zero_inject_equal=True,
                        anchor_kl=cm.loss(zF,zc,True),teacher_argmax=zF.argmax(-1),
                        attention_error=[error[i] for i in rr],alpha_mean=[alpha[i].mean() for i in rr],
                        grad_norm=[J[i].norm(dim=-1) for i in rr],raw=raw,U=U,I=I,audit=audit_raw))
    watch.mark('metrics_to_host')
    payload['times']=watch.total()
    payload['forward_calls']=sum(x['calls'] for x in payload['times'].values())
    payload['reverse_calls']=8+(audit_raw['extra']['extra_vjp'] if audit_raw else 0)
    payload['max_gpu_bytes']=torch.cuda.max_memory_allocated(ctx) if ctx.type=='cuda' else 0
    return payload

def build_meta(m,cap,count):
    import core9
    width=check_width(m.rule)
    anchor=core9.anchors(m.tag,cap)
    menus=core9.menus(anchor)
    assert core9.units(m.rule['price'],anchor)==cap
    p=type('Holder',(),{'model':m})
    S,rr=cm.readers(p)
    assert S==len(width)-1
    return dict(width=width,cap=cap,anchor=anchor,menu=menus,S=S,readers=rr,
                count=count,tag=m.tag,parents=core9.SPLIT['ring'][:count],
                budget=8,seed0=list(cm.SEEDS),audit_pages=list(AUDIT_PAGES),
                audit_arm=dict(source=S-2,u=[2,1],S=S,v=[5,5]),
                basis='balanced-per-position Householder, teacher probabilities float64',
                tariff='sum_s width_s*(k_s+v_s)',anchor_rule='joint_rate')


def train(m,dest,cap,count,with_audit=True):
    import core9
    out=Path(dest)/('c'+str(cap))
    out.mkdir(exist_ok=False)
    meta=build_meta(m,cap,count)
    meta['extra_audit']=with_audit
    save(out/'meta.json',meta)
    start=core9.cuda()
    refs=core9.SPLIT['calibration'][m.tag]
    assert len(refs)==12 and len(set(meta['parents']))==count
    itr=core9.pages(m,'cal')
    payloads=[];init=time.process_time()
    for idx in range(count):
        t=core9.cuda()
        torch.cuda.reset_peak_memory_stats()
        p=next(itr)
        assert p.idx==idx
        ready=core9.cuda()
        payload=page(p,meta,refs[idx],with_audit=with_audit)
        assert payload['index']==idx
        payload['capture_and_generate_s']=ready-t
        payload['teacher_greedy_steps']=len(p.teacher()[0]['ids'])+int(p.teacher()[0]['eos'])
        payload['elapsed_s']=core9.cuda()-t
        save(out/f'page{idx:02d}.json',payload)
        payloads.append(payload)
        print('C',cap,'page',idx,'T',payload['T'],'s',round(payload['elapsed_s'],3),
              'MiB',payload['max_gpu_bytes']//2**20,'fwd',payload['forward_calls'],
              'vjp',payload['reverse_calls'],flush=True)
        del p
    itr.close()
    stop=core9.cuda()
    tdp=time.process_time()
    layouts,folds=c9dp.audit(meta,payloads)
    assert all(core9.units(m.rule['price'],lo)==cap for lo in layouts.values())
    stopdp=core9.cuda()
    save(out/'layouts.json',layouts)
    save(out/'folds.json',folds)
    save(out/'time.json',dict(cal_elapsed_s=stop-start,dp_wall_s=stopdp-stop,dp_cpu_s=time.process_time()-tdp,
                  total_cpu_s=time.process_time()-init,forward_single=sum(pg['forward_calls'] for pg in payloads),
                  vjp=sum(pg['reverse_calls'] for pg in payloads),capture_calls=count,
                  teacher_greedy_steps=sum(pg['teacher_greedy_steps'] for pg in payloads),
                  peak_gpu_bytes=max(pg['max_gpu_bytes'] for pg in payloads),
                  artifacts={f.name:sha(f) for f in sorted(out.glob('*.json'))}))
    print('C done',cap,round(stop-start,2),'DP',round(stopdp-stop,2),flush=True)


def run(dest,tag='B',count='12',caps='54,45'):
    import core9,engine4
    import quant,bits
    count=int(count)
    assert 1<=count<=12 and tag=='B'
    caplist=[int(x) for x in caps.split(',')]
    assert len(set(caplist))==len(caplist) and set(caplist)<={54,45}
    d=Path(dest);d.mkdir(exist_ok=False,parents=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    t0=time.perf_counter()
    m=engine4.Model(tag)
    elapsed=core9.cuda()-t0
    deps={Path(mod.__file__).name:sha(mod.__file__) for mod in (cm,c9dp,engine4,quant,bits,core9)}
    save(d/'env.json',dict(stamp=core9.stamp(m,__file__),deps=deps,tag=tag,count=count,
           caps=caplist,load_s=elapsed,version=1,tf32=False,
           device_uuid=str(getattr(torch.cuda.get_device_properties(0),'uuid',None))))
    for cap in caplist:
        train(m,d,cap,count)
    print('finished',caplist,'elapsed',core9.cuda()-t0,flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])

