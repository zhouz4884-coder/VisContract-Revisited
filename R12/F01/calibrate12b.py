"""No score or DEV imports. Every candidate is evaluated as one unpadded sequence."""
from sys12 import *
from design12 import grid
import itertools
CAND=list(itertools.product(GRID,repeat=2))
def choose(x):
 a=np.asarray(x,dtype=np.float64)
 assert a.shape==(12,81)and np.isfinite(a).all()
 def which(y,kind=None):
    ids=[i for i,(k,v)in enumerate(CAND) if (kind!='K'or v==1.)and(kind!='V'or k==1.)]
    val=min(y[i]for i in ids)
    valid=[i for i in ids if y[i]-val<=1.e-10*max(1.,abs(val))]
    sel=min(valid,key=lambda i:(sum((b-1)**2 for b in CAND[i]),CAND[i]))
    return dict(i=sel,g=CAND[sel],best=y[sel],nearest=sorted(y[i]for i in ids)[1]-val,ties=len(valid),
        boundary=[z in [GRID[0],GRID[-1]]for z in CAND[sel]])
 y=a.mean(0)
 best=which(y);loo=[]
 for j in range(12):
    r=which(np.delete(a,j,0).mean(0))
    r.update(j=j,held=a[j,r['i']],held_default=a[j,CAND.index((1.,1.))],
        distance=math.dist(best['g'],r['g']))
    loo.append(r)
 far=max(loo,key=lambda d:(d['distance'],-d['j']))
 return dict(best=best,loo=loo,stress=far,soloK=which(y,'K'),soloV=which(y,'V'),default=y[CAND.index((1.,1.))],mean=y.tolist(),
     held_avg=float(np.mean([v['held']for v in loo])),same=sum(t['i']==best['i']for t in loo))
def fit(sh,seq,z,n,scope,pl):
 p=sh.p;idx=list(range(len(p.full)))if scope=='ALL'else pl['glob']
 hd=key([i for i in idx]);allg=[];checks=[];out={}
 t0=clock()
 for t in range(2):
    for g in GRID:
        seg=[sh.col(i,t,g if i in idx else 1.)for i in range(len(p.full))]
        if g==1:assert all(torch.equal(a,sh.col(i,t))for i,a in enumerate(seg))
        out[t,g]=seg
        checks.append([t,g,sum(not torch.equal(v,sh.col(i,t))for i,v in enumerate(seg))])
        assert checks[-1][-1]==(0 if g==1 else len(idx)),checks[-1]
        assert all(torch.equal(v[:,:,:p.s],p.full[i][t][:,:,:p.s])for i,v in enumerate(seg))
 t1=clock()
 for i,(g1,g2)in enumerate(CAND):
    blocks=list(zip(out[0,g1],out[1,g2]))
    logits=x.ready(x.rows(p,[(p.start,blocks)]),seq,len(z))[0]
    assert logits.shape==z.shape
    cost=kld(z,logits);allg.append(cost.tolist())
    if i==CAND.index((1.,1.)):
        native=H(c.blob(logits))
        regen=x.ready(x.rows(p,[(p.start,sh.blocks())]),seq,len(z))[0]
        assert torch.equal(logits,regen)
 t2=clock()
 return dict(raw=allg,loss=np.mean(np.asarray(allg,np.float64),1).tolist(),sha=sh.meta['sha'],active=idx,default_logits=native,
             decode_s=t1-t0,forward_s=t2-t1,checks=checks,unique=len(sh.memo),vocab=z.size(-1))
def finalize(d,cell):
 rows=[rd(d/cell/f'i{j:02d}.json')for j in range(12)]
 grids={};asset={};same=[]
 for scope,n in grid(cell):
    tag=scope+'_'+n
    a=np.array([u['grids'][tag]['loss']for u in rows])
    grids[tag]=choose(a)
    grids[tag]['sha']=H(a.astype('<f8').tobytes())
    if cell.startswith('Q') and scope=='ALL' and ('GLOBAL_'+n) in rows[0]['grids']:
        assert np.array_equal(a,[u['grids']['GLOBAL_'+n]['loss']for u in rows])
        same.append(tag)
 for sc in ('GLOBAL','ALL'):
    n0,n1=('24','42')if cell.endswith('kivi')else ('12','21')
    if sc+'_'+n0 not in grids:continue
    g1=grids[sc+'_'+n0]['best']['g'];g2=grids[sc+'_'+n1]['best']['g']
    h=struct.pack('<4f',*g1,*g2)
    digest=save(d/cell/(sc+'.f32'),h)
    asset[sc]=dict(sha=digest,logical=len(h),actual=(d/cell/(sc+'.f32')).stat().st_size)
 save(d/cell/'cal.json',dict(cell=cell,at=utc(),tables=grids,assets=asset,grid=CAND,qalias=same,pages=[hfile(d/cell/f'i{j:02d}.json')for j in range(12)]))
@torch.no_grad()
def execute(job,t):
 sig=check_protocol();d=D/'cal'/job;d.mkdir()
 m,env=setup(t)
 save(d/'env.json',dict(**env,protocol=sig,stage='CAL',args=sys.argv))
 for j in range(12):
    torch.cuda.reset_peak_memory_stats();start=clock()
    p,seq,T,z,cap=cal11.get(m,j)
    assert hfile(calpath(t,j)/f'c{j:02d}.pt')==calmeta(t,j)['tensor']
    assert p.src==legal(t,j,True)['src'] and key(seq)==calmeta(t,j)['history']and T==len(z)
    chk=cal11.reference(m,p,seq,T,z,cap);del cap
    for co in codeclist(t):
        s0=clock();cell=t+'_'+co;f=d/cell;out=f/'store'/str(j);pl=catalog(t,co)
        names=['24','42','22']if co=='kivi'else['12','21','22']
        records,meta=encode(p,co,names,out,verify=True)
        s1=clock();results={}
        for scope,n in grid(cell):
            tag=scope+'_'+n;obj=records[n]
            if scope=='ALL'and list(pl['glob'])==list(range(len(p.full)))and 'GLOBAL_'+n in results:
                results[tag]=dict(**results['GLOBAL_'+n],alias='GLOBAL_'+n)
                continue
            sh=Pack(readfile(out/(obj['sha']+'.bin'),obj),obj,p,co)
            results[tag]=fit(sh,seq,z,n,scope,pl)
            del sh
        r=dict(cell=cell,j=j,src=p.src,N=p.N,s=p.s,history=key(seq),T=T,cal_check=chk,archive=records,metadata=meta,candidates=CAND,
          grids=results,encode_s=s1-s0,elapsed=clock()-s0,peak=torch.cuda.max_memory_allocated(),at=utc())
        save(f/f'i{j:02d}.json',r);print(cell,j,T,round(r['elapsed'],2),r['peak']>>20,flush=True)
    del p,seq,z
    print('page',j,round(clock()-start,2),flush=True)
 for co in codeclist(t):finalize(d,t+'_'+co)
 print('complete',job,flush=True)
if __name__=='__main__':execute(*sys.argv[1:])
