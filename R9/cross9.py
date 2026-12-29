"""One private source, within-row fixed price. Experimental 17 slots, independent decode, no label access."""
import core9 as c,engine4 as e,c9math as h,low_archive as ar,quant,archive,sys,torch,math
from pathlib import Path
from transport9 import configure
def make(m):
    G=m.rule['sources']['global'];P=G[-2]
    assert m.rule['owner'].count(P)==1
    w=m.rule['price'];cap=int(sum(w)//min(w)*(3 if m.tag=='B'else 2.5))
    x=c.anchors(m.tag,cap);width=sum(x[P])
    plans={}
    for k in range(1,min(4,width)):
        z=x.copy();z[P]=[k,width-k]
        assert c.units(w,z)==cap
        for mode in ['ls','all','only','other','norm']:plans[str(k)+'_'+mode]=z
    assert x in plans.values()
    return G,P,cap,plans
def recode(p,plan,raw,mode,G,P):
    data=bytearray(raw);pos=4*(8+p.model.L+5*len(plan))
    for i,kv in enumerate(plan):
        for side,n in enumerate(kv):
            x=p.full[i][side][:,:,p.s:];hh,d=x.shape[1::2];pos+=2*p.s*hh*d
            use=i in G and not side and (mode=='all'or(mode in ['only','norm']and i==P)or(mode=='other'and i!=P))
            if use:
                mu,v,t=quant.prepare(x,i,side);vals,cuts=quant.centers(n,x.device)
                u=vals[torch.bucketize(t,cuts,out_int32=True)]
                uu=u.square().sum(-1).clamp_min(1.e-12);xx=v.square().sum(-1);xv=(v*u).sum(-1)
                gain=(xx/uu).sqrt()if mode=='norm'else xx/xv.clamp_min(1.e-12)
                a=pos+2*hh*d;b=a+2*hh*p.N
                assert data[a:b]==quant.pack((xv/uu).half())and torch.isfinite(gain.half()).all()
                data[a:b]=quant.pack(gain.half())
            pos+=quant.rate(d,hh,p.N,n)
    assert pos==len(data)==len(raw)
    return data
@torch.no_grad()
def run(job,tag):
    configure();d=Path(job);d.mkdir();m=e.Model(tag)
    removed=archive.strip(m);G,P,cap,plans=make(m)
    c.write(d/'env.json',dict(**c.stamp(m,__file__),P=P,G=G,cap=cap,plans=plans,side=c.digest('side_split.json'),
                 removed=removed,proposal=c.digest('boundary9.zh.md')))
    for j,p in enumerate(c.pages(m,'side')):
        t=c.cuda();old={};files={};packets=[(p.start,p.full)]
        folder=d/'files'/str(p.idx);folder.mkdir(parents=True)
        for k,v in plans.items():
            a,b=k.split('_')
            if a not in old:old[a]=p.packet(v)
            raw=recode(p,v,old[a],b,G,P)
            assert len(raw)==c.bill(m.rule,v,p.N,p.s)
            fp=folder/(k+'.bin')
            with fp.open('xb')as f:f.write(raw)
            files[k]=dict(sha=c.digest(fp),bytes=len(raw))
            packets.append(ar.parse(m,fp.read_bytes()))
        assert len({v['bytes']for v in files.values()})==1
        packets.extend([packets[0]]*(17-len(packets)))
        ctrl=ar.replay(m,packets)
        aa,zz=p.histories()
        z1,y=ctrl.answer_rows([aa]*17)
        ctrl.maxlen=len(zz);ctrl.padding=torch.zeros(17,device='cuda',dtype=torch.long)
        ctrl.padmask=torch.zeros((17,len(zz)),dtype=e.DT,device='cuda')
        z2=ctrl.forward(torch.tensor([zz]*17,device='cuda'))[0][:,0]
        assert torch.equal(z1[0],z1[-1]) and torch.equal(z2[0],z2[-1])
        kl1=h.loss(z1[:1],z1,True);kl2=h.loss(z2[:1],z2,True)
        more=[p.seq(1,w['text'])for w in y]
        _,b=ctrl.answer_rows(more);assert y[0]==y[-1]and b[0]==b[-1]
        rows={k:dict(first=y[i],own=b[i],history=c.identity(more[i]),kl=[float(kl1[i]),float(kl2[i])])for i,k in enumerate(['full']+list(plans))}
        c.write(d/f'i{j:04d}.json',dict(index=p.idx,src=p.src,qids=p.meta['qids'],files=files,answers=rows,
              hist=[c.identity(aa),c.identity(zz)],peak=torch.cuda.max_memory_allocated(),sec=c.cuda()-t))
        print(j,p.idx,round(c.cuda()-t,2),flush=True)
    print('completed',j+1)
if __name__=='__main__':run(*sys.argv[1:])