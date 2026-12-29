"""New process. Evaluate all corners, only after validating the hash of every prediction file."""
from pathlib import Path
import os,sys,time,torch,json
import core9 as c,grids9 as g,c9math as h,engine4 as e
from tri9 import shaZ
def unlock():
    d=Path('Forecast');lock=d/'forecast.lock.json'
    assert c.digest(lock)=='8f61c01cda0bb2c463218b493395a67b7ca08754dcbedc45fb10c67030fe8361'
    a=c.read(lock)
    assert all(c.digest(d/f)==v for f,v in a['hashes'].items())and len(a['hashes'])==38
    assert c.read(d/'env.json')['tables']==g.GRIDS
    assert c.digest('c9math.py')==c.read(d/'env.json')['formulas']
    return c.digest(lock)
def evaluate(zf,zlist,pred):
    z00,z10,z01,z11=zlist
    u=[float(h.loss(zf,y))for y in zlist]
    pl=z10.double()+z01.double()-z00
    plus=float(h.loss(zf,pl));G=plus-u[1]-u[2]+u[0];R=u[-1]-plus
    assert abs(G-pred['G'])<1e-8 and abs(u[0]-pred['Dc'])<1.e-8
    W=h.bucket(zf.double().softmax(-1),7)
    rho=h.project(W,z11.double()-pl)
    vals={}
    for n in ['later','all']:
        hh=torch.tensor(pred['h_'+n],device=z11.device,dtype=torch.float64)
        y=h.project(W,pl-zf)+hh
        err=rho-hh
        diff=abs(float((y+err).square().sum()-y.square().sum()))
        bound=float(2*y.norm()*err.norm()+err.square().sum())
        assert diff<=bound+1.e-7
        vals[n]=dict(absolute_residual_gain=abs(R)-abs(R-pred['R_'+n]),distance=float(err.norm()),
            residual_norm=float(rho.norm()),cosine=float(hh@rho/(hh.norm()*rho.norm()).clamp_min(1.e-30)),bound=bound,square_diff=diff)
    return dict(kl=u,plus=plus,g0=u[1]-u[0],g1=u[3]-u[2],gamma=G+R,G=G,R=R,projected_residual=rho.tolist(),compare=vals)
@torch.no_grad()
def run(job):
    locked=unlock();d=Path(job);d.mkdir(exist_ok=False);m=e.Model('B')
    c.write(d/'env.json',dict(**c.stamp(m,__file__),forecast=locked,unlock_time=time.time(),tables=g.GRIDS))
    allplans={c.identity(z):z for group in g.GRIDS.values()for z in group}
    j=0
    for part in ('cal','dev'):
        for p in c.pages(m,part):
            t=c.cuda();previous=c.read(f'Forecast/i{j:04d}.json')
            assert p.src==previous['src']and p.idx==previous['idx']and previous['teacher']==p.teacher()
            files={}
            if part=='dev':
                for k,layout in allplans.items():
                    files[k]=p.archive(layout,d/'files'/str(p.idx)/(k+'.bin'))
            start=c.cuda()
            turns=[]
            for seq,meta in zip([p.seq(0)]if part=='cal'else p.histories(),previous['turns']):
                x=torch.tensor([seq],device='cuda')
                zf=h.forward(p,x,1)
                assert c.identity(seq)==meta['history']and shaZ(zf)==meta['teacher']
                z={k:h.forward(p,x,1,plan)for k,plan in allplans.items()}
                assert all(shaZ(z[k])==a for k,a in meta['predicted'].items())
                rows={key:evaluate(zf,[z[c.identity(q)]for q in grid],meta['rows'][key])for key,grid in g.GRIDS.items()}
                turns.append(dict(rows=rows,history=meta['history'],logits={k:shaZ(y)for k,y in z.items()}))
            q=dict(part=part,index=p.idx,src=p.src,N=p.N,s=p.s,turns=turns,files=files,codec_seconds=start-t,eval_seconds=c.cuda()-start,
                forwards=len(turns)*(len(allplans)+1),peak=torch.cuda.max_memory_allocated())
            c.write(d/f'i{j:04d}.json',q);j+=1
            print(j,part,p.idx,round(c.cuda()-t,2),flush=True)
    print('completed',j,flush=True)
if __name__=='__main__':run(*sys.argv[1:])