"""CAL entry. No DEV tables, layout choices or scores are read."""
import sys,json,os,time,math
from pathlib import Path
import numpy as np,torch
import exec10 as x,codec10 as c,risk10c as r
from base10 import rd,key,write,H,digest,clock,W
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
def check():
    k=rd('protocol.lock.json');assert k['allow']==digest(ROOT/'R10/allow10.json')
    assert k['rules']==digest('kit/R11_Goal.md') and k['history']==digest('layout11_history.json')
    assert all(digest(Path('deps')/f)==h for f,h in rd('inputs11.json')['deps'].items())
def calfolder(tag):return ROOT/'R10'/('RiskQ/reference' if tag=='Q'else 'Cal'+tag)
def jobenv(m):
    return dict(tag=m.tag,argv=sys.argv,utc=time.time(),cpu=sys.version,torch=torch.__version__,devices=str(torch.cuda.get_device_properties(0).uuid),
          env=m.env,lock=digest('protocol.lock.json'),history=digest('layout11_history.json'))
def get(m,j):
    p,seq,T,z,cap=x.readcal(calfolder(m.tag),m,j)
    if m.tag=='Q':p.n=p.N;p.blocks=p.full
    u=rd('cal11.json')[m.tag][j]
    assert T==u['T']and key(seq)==u['history']and p.src==u['src']
    assert list(cap)==m.rule['full']
    return p,seq,T,z,cap
def reference(m,p,seq,T,z,cap):
    z2,c2=x.watch(p,seq,T)
    assert torch.equal(z2,z)
    for i in cap:assert all(torch.equal(a,b)for a,b in zip(c2[i],cap[i]))
    return dict(sha=H(c.blob(z)),maxerror=float((z-z2).abs().max()),T=T,L=len(seq),qkv={i:[list(a.shape)for a in ss]for i,ss in cap.items()})
def table(p,cap,T,codec):
    sh=c.Shelf(p,codec);rr={};m=p.model
    for l,qkv in cap.items():
        s=m.rule['owner'][l];g=x.group_fields(p,qkv,s,T)
        k1=sh.col(s,0,1,'LS')[0,:,p.s:].float()
        u=(g.q@k1.transpose(-1,-2)).double().logsumexp(-1)-g.T.double()
        # Direct, double logsumexp for both sides, including the identical nonvisual scores.
        q,k,v=qkv;d=g.d;tp=torch.cat((p.full[s][0][:,:,:p.s],k),2)[0].float()
        tv=g.q@tp.transpose(-1,-2);L=k.size(2)
        tv[...,p.s:]+=torch.full((T,L),-torch.inf,device=k.device).triu_(1+L-T).repeat(g.g,1)
        ts=tv.double().logsumexp(-1)
        bf=g.z.double().logsumexp(-1)-ts;u=u+g.T.double()-ts
        assert torch.isfinite(bf).all()and torch.isfinite(u).all()
        rr[l]=dict(s=s,G=g.g,T=T,bf=bf.tolist(),raw=u.tolist(),h=((g.z.double().log_softmax(-1).exp()*(g.z.double().log_softmax(-1)+math.log(p.N))).sum(-1)/math.log(p.N)).tolist())
    return rr
def cf(p,seq,T,z,d,j,batch=14):
    sh=c.Shelf(p,'rtn',d/'sides'/str(j))
    samples=[];S=len(p.full);A=[[16,16]]*S
    for i in range(S):
        for pair in r.dp.ACTIONS:
            v=A.copy();v[i]=list(pair);v0=p.full.copy()
            v0[i]=tuple(sh.col(i,l,b,'RTN')for l,b in enumerate(pair))
            samples.append((v0,v,'RTN'))
    scores,stat=r.cal_batches(p,seq,T,z,samples,'rtn',None,batch)
    return dict(costs=scores.mean(-1).reshape(S,25).tolist(),exact=scores.tolist(),columns=sh.columns,times=stat)
@torch.no_grad()
def run(job,tag):
    check()
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(1)
    d=Path(job);d.mkdir()
    m=x.make_model(tag)
    if tag!='Q':
        import archive
        archive.strip(m)
    write(d/'env.json',jobenv(m))
    for j in range(12):
        t=clock();p,seq,T,z,cap=get(m,j)
        verify=reference(m,p,seq,T,z,cap)
        out=dict(j=j,src=p.src,N=p.N,s=p.s,T=T,history=key(seq),verify=verify,rope_delta=p.delta)
        for kind in (['rot','rtn']if tag in 'BMQ'else ['rot']):
            out[kind]=table(p,cap,T,kind)
        if tag=='Q':
            if j==0:
                sh=c.Shelf(p,'rtn')
                pk,rec=c.store_one(sh,d/'probe',[[1,2]]*28,'RTN')
                assert pk[0]==p.start
                zt=x.ready(x.rows(p,[pk]),seq,T)
                assert torch.isfinite(zt).all()
                write(d/'probe.json',dict(archive=rec,N=p.N,s=p.s,delta=p.delta,peak=torch.cuda.max_memory_allocated(),heads=verify))
                print('Q RTN CAL0 smoke',p.N,rec['bytes'],flush=True)
                del sh,pk
            out['cf']=cf(p,seq,T,z,d,j)
        out.update(sec=clock()-t,peak=torch.cuda.max_memory_allocated())
        write(d/f'i{j:02d}.json',out)
        print(j,p.N,T,round(out['sec'],2),out['peak']>>20,flush=True)
        del p,seq,T,z,cap,out
    print('completed',job)
if __name__=='__main__':run(*sys.argv[1:])