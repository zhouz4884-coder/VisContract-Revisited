"""Strong control. Reuse original LS files. No fitting, no extra bytes, same P as Cross."""
from pathlib import Path
import torch,sys,math,struct,numpy as np
import core9 as c,c9math as h,bits,quant,engine4 as e,low_archive as ar,archive
from transport9 import configure
def ratio(n,d):
    if n==1:return 1/(1/d+(1-1/d)*2/math.pi)
    levels=bits.codebook(n)
    edges=(levels[:-1]+levels[1:])/2
    probs=np.diff(np.array([0.]+[.5*math.erfc(-float(x)/math.sqrt(2))for x in edges]+[1.]))
    return float(1/(probs@levels.astype(float)**2))
def patch(buf,P,variant):
    _,_,L,O,s,N,_,_=struct.unpack_from('<8i',buf)
    pos=4*(8+L+5*O)
    raw=bytearray(buf)
    for i in range(O):
        hh,d,n,b,v=struct.unpack_from('<5i',raw,4*(8+L+5*i))
        assert n==N
        for side,nb in enumerate((b,v)):
            pos+=2*hh*d*s
            if i==P and side==0:
                start=pos+2*hh*d
                g=torch.frombuffer(raw,dtype=torch.float16,count=N*hh,offset=start)
                factor=ratio(b,d)
                if variant=='unit':factor=math.sqrt(factor)
                if variant=='first'and b>1:factor=1.
                g.copy_((g.float()*factor).half())
            pos+=quant.rate(d,hh,n,nb)
    assert pos==len(raw)
    return raw
@torch.no_grad()
def run(job,tag):
    configure();m=e.Model(tag);cut=archive.strip(m);d=Path(job);d.mkdir()
    source=Path('Cross'+tag);old=c.read(source/'env.json')
    P=old['P'];names=['full']+[str(k)+'_'+v for k in [1,2]for v in ['ls','only','const','unit','first','norm','other','all']]
    c.write(d/'env.json',dict(**c.stamp(m,__file__),P=P,origin=c.digest(source/'env.json'),cut=cut,methods=names,
                reason='same-source analytic constant control for the previously observed interaction',control2=ratio(2,512)))
    for j,p in enumerate(c.pages(m,'side')):
        t=c.cuda();prev=c.read(source/f'i{j:04d}.json')
        assert prev['src']==p.src
        pk=[(p.start,p.full)];files={}
        for key in names[1:]:
            n,mode=key.split('_');new=mode in ['const','unit','first'];src=n+'_ls' if new else key
            f=source/'files'/str(p.idx)/(src+'.bin')
            assert c.digest(f)==prev['files'][src]['sha']
            raw=f.read_bytes();files[key]=dict(source=src,sha=c.digest(f),bytes=len(raw))
            if new:raw=patch(raw,P,mode)
            pk.append(ar.parse(m,raw))
        ctrl=ar.replay(m,pk);aa,zz=p.histories();z1,y=ctrl.answer_rows([aa]*17)
        ctrl.maxlen=len(zz);ctrl.padding=torch.zeros(17,dtype=torch.long,device='cuda')
        ctrl.padmask=torch.zeros((17,len(zz)),dtype=e.DT,device='cuda')
        z2=ctrl.forward(torch.tensor([zz]*17,device='cuda'))[0][:,0]
        more=[p.seq(1,w['text'])for w in y];_,b=ctrl.answer_rows(more)
        ans={k:dict(first=y[i],own=b[i],kl=[float(h.loss(z[0],z[i]))for z in (z1,z2)])for i,k in enumerate(names)}
        assert ans['1_const']==ans['1_first'] and ans['2_ls']==ans['2_first']
        c.write(d/f'i{j:04d}.json',dict(index=p.idx,src=p.src,qids=p.meta['qids'],inputs=files,answers=ans,
              hist=[c.identity(aa),c.identity(zz)],peak=torch.cuda.max_memory_allocated(),sec=c.cuda()-t))
        print(j,p.idx,round(c.cuda()-t,2),flush=True)
    print('completed',j+1)
if __name__=='__main__':run(*sys.argv[1:])