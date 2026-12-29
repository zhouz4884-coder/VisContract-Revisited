"""Freeze the three-cell forecast. This program refuses all withheld 11 layouts."""
import sys,os,json,time,math,hashlib
from pathlib import Path
import torch,numpy as np
import engine4 as e,core9 as c,grids9 as d,c9math as h
def shaZ(z):return hashlib.sha256(z.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def bypage(p,seq,audit,num):
    x=torch.tensor([seq],device='cuda');assert p.start+x.size(1)+24<p.model.rule['window']
    zF=h.forward(p,x,1);P=zF.double().softmax(-1)
    W,meta=h.bucket(P,7,info=True);S,rr=h.readers(p)
    cache={};blocked={c.identity(a[-1])for a in d.GRIDS.values()}
    def call(plan):
        name=c.identity(plan);assert name not in blocked
        if name not in cache:cache[name]=h.response(p,x,1,p.layout(plan),rr)
        return cache[name]
    anchors={};out={};extra=0;extra_fp=0
    for label,grid in d.GRIDS.items():
        C,U,V=grid[:3];cc=c.identity(C);zc,qc=call(C)
        if cc not in anchors:
            z0,q,al,J,err=h.jacobian(p,x,1,p.layout(C),rr,W)
            assert torch.equal(zc,z0) and all(torch.equal(q[i],qc[i])for i in rr)
            anchors[cc]=(al,J,err)
        al,J,err=anchors[cc]
        zu,qu=call(U);zv,_=call(V)
        H=h.local_H(p,x.size(1),qc,qu,al,p.kv(S,C[S]),p.kv(S,V[S]))
        hl,ha,individual=h.project_H(J,H,rr)
        r=h.predictions(zF,zc,zu,zv,hl,ha,W)
        r.update(by_reader=individual.tolist(),alpha_H=[float(H[i].norm())for i in rr],
            q_shift=[float((qu[i]-qc[i]).norm())for i in rr],jump=float((ha-hl).norm()),
            error=max(float(u)for u in err.values()))
        if label in ('N','X','W')and audit:
            r['audit']=h.audit_h(p,x,1,p.layout(C),zF,zc,zu,zv,rr,H,W,hl,num)
            extra+=r['audit']['extra_vjp'];extra_fp+=r['audit']['extra_forward']
            r['random']=[]
            for seed in h.SEEDS:
                mat=h.random_rows(P,seed+num);b=torch.zeros(8,device=zc.device,dtype=torch.double)
                a=h.predictions(zF,zc,zu,zv,b,b,mat)
                r['random'].append([a[t]for t in ('P_u','P_v','P_cross','P_g1')])
        out[label]=r
    assert len(cache)==d.validate()[0]
    return dict(rows=out,history=c.identity(seq),length=x.size(1),teacher=shaZ(zF),
        predicted={k:shaZ(v[0])for k,v in cache.items()},basis=meta,calls=1+len(cache)+len(anchors)+extra_fp,vjps=len(anchors)*7+extra,first=int(zF.argmax()))
def summarize(rows):
    out={}
    for name in d.GRIDS:
        items=[t['rows'][name]for q in rows for t in q['turns']]
        vals={k:float(np.mean([z[k]for z in items]))for k in ('g0','G','Dplus','R_later','R_all','g1_CG','g1_CH','g1_CH_all','F_g1','P_g1')}
        vals.update({k+'_choice':int(vals[k]<0.)for k in ('g0','g1_CG','g1_CH','g1_CH_all')})
        out[name]=vals
    return out
@torch.no_grad()
def run(job):
    d.validate();root=Path(job);root.mkdir(exist_ok=False)
    st=time.perf_counter();m=e.Model('B')
    c.write(root/'env.json',dict(**c.stamp(m,__file__),formulas=c.digest(h.__file__),tables=d.GRIDS,grids=c.digest(d.__file__),load=c.cuda()-st))
    all_items={};j=0
    for part in ['cal','dev']:
        rows=[];prev=c.cuda()
        for i,p in enumerate(c.pages(m,part)):
            times=[bypage(p,seq,i<4 and r==0,i*2+r)for r,seq in enumerate([p.seq(0)] if part=='cal'else p.histories())]
            q=dict(part=part,src=p.src,idx=p.idx,ids=[u['id']for u in p.qs],turns=times,N=p.N,s=p.s,
                 cost_s=c.cuda()-prev,peak=torch.cuda.max_memory_allocated(),teacher=p.teacher())
            rows.append(q);c.write(root/f'i{j:04d}.json',q)
            print(part,i,p.idx,round(q['cost_s'],2),q['peak']//2**20,flush=True)
            j+=1;prev=c.cuda()
        all_items[part]=summarize(rows)
        if part=='cal':
            c.write(root/'calibration.lock.json',dict(utc=time.time(),rules=all_items[part],origin='12 R5 questions, first-token loss; never condition on held-out questions',hashes=[c.digest(k)for k in sorted(root.glob('i*.json'))]))
    c.write(root/'forecast.lock.json',dict(utc=time.time(),rules=all_items,hashes={k.name:c.digest(k)for k in sorted(root.glob('*.json'))}))
    print('completed',j,c.digest(root/'forecast.lock.json'),flush=True)
if __name__=='__main__':run(*sys.argv[1:])