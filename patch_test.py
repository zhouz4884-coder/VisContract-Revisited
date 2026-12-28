"""Causal test at a common input. Patch late-layer image increments before projection.
X and Y are complete paths with/without A. Capture from same-batch, unchanged donor arms."""
import thinstore as t
from bank import torch,sha,write
from pathlib import Path
import sys,time
class Probe:
    def __init__(self,p):
        self.p=p;self.pre=True;self.details=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;p=self.p;bs,H,L,D=q.shape
        A,B=p.get(i)
        K=torch.cat([A[None].expand(bs,-1,-1,-1),p.kt[i][None].expand(bs,-1,-1,-1),k],2)
        V=torch.cat([B[None].expand(bs,-1,-1,-1),p.vt[i][None].expand(bs,-1,-1,-1),v],2)
        # 11 10 01 00 [01 plus 11 visual] [11 plus 01 visual] [01 self] [01 shifted] [11 self]
        rows=[] if i<20 else ([2,3,4,6,7] if i<24 else [1,3])
        mask=t.mk_mask(bs,L,K.shape[2],[(j,0,p.n) for j in rows])
        x,w=t.ORIG(mod,q,K,V,mask,**kw)
        if i>=24:
            blank=t.mk_mask(bs,L,K.shape[2],[(j,0,p.n) for j in range(bs)])
            y,_=t.ORIG(mod,q,K,V,blank,**kw)
            d=x.float()-y.float()
            z=x.clone()
            for target,source in [(4,0),(5,2),(6,2),(7,0),(8,0)]:
                replacement=d[source].roll(1,0) if target==7 else d[source]
                z[target]=(y[target].float()+replacement).to(t.DT)
            self.details.append(torch.stack([d[0].norm(),d[2].norm(),(d[0]-d[2]).norm()]))
            return z,w
        return x,w
@torch.inference_mode()
def main():
    name,src,qs,style=sys.argv[1:]
    d=Path(name);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),script=sha(__file__),engine=sha(t.__file__),argv=sys.argv))
    arms='11 10 01 00 C reverse self01 shift self11'.split()
    tk,net=t.init();start=time.time();print('loaded')
    rows=t.questions(qs)
    for j,row in enumerate(rows):
        f=Path(src)/f"{row['index']:03d}_2g64.bin"
        page=t.Page(f);rr=[]
        for u in row['qs']:
            ctl=Probe(page)
            ans,x=t.forward(net,tk,page,t.suffix(tk,u['q'],style),arms,ctl,1)
            assert torch.equal(x[0],x[8]) and torch.equal(x[2],x[6])
            y=x[0].topk(2).indices
            fixed=x[:,y[0]]-x[:,y[1]]
            l=x.log_softmax(-1);fkl=(l[0].exp()*(l[0]-l)).sum(-1).clamp_min(0)
            rr.append(dict(key=u['id'],top1=dict(zip(arms,x.argmax(-1).tolist())),fixed=dict(zip(arms,fixed.tolist())),
                kl=dict(zip(arms,fkl.tolist())),delta=torch.stack(ctl.details).tolist()))
        write(d/f'i{j:04d}.json',dict(id=row['id'],index=j,sha=sha(f),N=page.n,B=page.B,bytes=page.length,rows=rr))
        print(j+1,round(time.time()-start,1),flush=True)
    print('completed',len(rows))
if __name__=='__main__':main()