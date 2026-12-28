"""One-batch crossed ablation of visual access in blocks 20:24 and 24:28.
All paths see identical questions. Quantized 2g64 only. Each arm returns first-step logits statistics."""
import thinstore as t
from pathlib import Path
from bank import torch,sha,write
import time,sys,json
class Cross(t.Paths):
    def __init__(self,p,arms):
        super().__init__(p,[(27,'all','all',p.n)]*len(arms))
        self.arms=arms;self.prefix=self.groups
        self.layouts={}
        # A,B/10: keep earlier block only. Woven splits keep four of eight.
        for phase in (True,False):
            by_l={}
            for l in range(28):
                tags=[]
                for x in arms:
                    state=x
                    if x.startswith('p'):state=x[1:] if phase else '11'
                    if x.startswith('d'):state='11' if phase else x[1:]
                    yes=l<20 or state in ('11','copy')
                    if not yes:
                        if state=='even':yes=l%2==0
                        elif state=='odd':yes=l%2==1
                        elif state=='abba':yes=l in (20,23,24,27)
                        elif state=='baab':yes=l in (21,22,25,26)
                        else:yes=state[int(l>=24)]=='1'
                    tags.append(('all',p.n) if yes else ('none',0))
                by_l[l]=tags
            self.layouts[phase]=by_l
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        self.groups=self.layouts[self.pre]
        if not self.pre and mod.layer_idx>=20:
            i=mod.layer_idx
            ind,pad=self.choices[i];n=self.p.n
            pad=[(j,0,n) for j,(_,sz) in enumerate(self.groups[i]) if sz==0]
            self.choices[i]=(self.positions.expand(len(self.arms),-1),pad)
        return super().__call__(mod,q,k,v,attention_mask,**kw)
@torch.inference_mode()
def main():
    name,src,qs,style=sys.argv[1:]
    d=Path(name);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),script=sha(__file__),engine=sha(t.__file__),argv=sys.argv))
    arms='11 10 01 00 p10 p01 p00 d10 d01 d00 even odd abba baab copy'.split()
    tk,net=t.init();start=time.time();print('loaded')
    rows=t.questions(qs)
    for j,row in enumerate(rows):
        f=Path(src)/f"{row['index']:03d}_2g64.bin"
        page=t.Page(f);rr=[]
        for u in row['qs']:
            ctl=Cross(page,arms)
            ans,x=t.forward(net,tk,page,t.suffix(tk,u['q'],style),arms,ctl)
            assert torch.equal(x[0],x[-1]) and ans['11']==ans['copy']
            for b in ('10','01','00'):
                assert torch.equal(x[0],x[arms.index('d'+b)]) and torch.equal(x[arms.index(b)],x[arms.index('p'+b)])
            l=x.log_softmax(-1);fkl=(l[0].exp()*(l[0]-l)).sum(-1).clamp_min(0)
            best,second=x[0].topk(2).indices; fixed=x[:,best]-x[:,second];margin=x[:,best].clone()
            x[:,best]=-torch.inf
            margin-=x.amax(-1)
            rr.append(dict(key=u['id'],output=ans,fixed=dict(zip(arms,fixed.tolist())),kl=dict(zip(arms,fkl.tolist())),margin=dict(zip(arms,margin.tolist()))))
        write(d/f'i{j:04d}.json',dict(id=row['id'],index=j,sha=sha(f),N=page.n,B=page.B,bytes=page.length,rows=rr))
        print(j+1,round(time.time()-start,1),flush=True)
    print('completed',len(rows))
if __name__=='__main__':main()
