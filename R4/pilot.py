"""Paired intervention: all branches use one unchanged R2 file. Masking is diagnostic; not performance."""
from pathlib import Path
import sys,math,json,time,torch,hashlib
sys.path.append(str(Path(__file__).resolve().parents[1]))
import packed_read as pr, thinstore as t
from bank import DT,write,sha
windows={'front':(15,16,17,18),'mid':(19,20,21,22),'spaced':(20,22,24,26),'last':(24,25,26,27)}
names=['full','quarter','front','mid','spaced','last','qfront','qmid','qspaced','qlast','boost','decode','prefill','quarter_late','all2']
def budget(name,i,N):
    b=math.ceil(N/4)
    if name in windows:
        small=math.ceil(N/16);avail=13*b-9*small
        return avail//4+int(windows[name].index(i)<avail%4) if i in windows[name] else small
    return b
class Mix:
    def __init__(self,p):
        self.p=p;self.pre=True;self.ids={};self.reads={};self.masks={}
        self.n=p.n;self.b=p.B;self.hist=[]
    def table(self):
        N=self.n
        reg=(torch.arange(self.b,device='cuda')*4).clamp_max(N-1)
        for i in range(15,28):
            rec={}
            for arm in names:
                if arm in ('full','all2'):continue
                m=budget(arm,i,N)
                ids=self.rank[:m].sort().values
                if arm.startswith('q') and arm[1:] in windows and i not in windows[arm[1:]]:ids=reg
                if arm=='quarter_late' and i<20:ids=reg
                rec[arm]=ids
            self.ids[i]=rec
        for arm in names:
            if arm not in ('full','all2'):assert sum(self.ids[i][arm].numel() for i in range(15,28))==13*self.b
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        p=self.p;i=mod.layer_idx;z=p.counts[i];L=q.shape[2]
        A,B=p.fetch(i)
        K=torch.cat([A[None].expand(len(names),-1,-1,-1),p.pt[i,0][None].expand(len(names),-1,-1,-1),k],2)
        V=torch.cat([B[None].expand(len(names),-1,-1,-1),p.pt[i,1][None].expand(len(names),-1,-1,-1),v],2)
        if self.pre and i==14:
            assert torch.equal(q[:1].expand_as(q),q)
            self.rank=torch.argsort(t.score(q[0],A,K[0,:,z:],kw['scaling']),descending=True,stable=True)
            self.table()
        if i<15:
            mask=t.mk_mask(1,L,K.size(2),[])
            if i<12:mask[:,:,:,:z]=math.log(p.n/z)
            self.hist.append([z]*len(names))
        else:
            bias=torch.zeros(len(names),1,1,K.size(2),device='cuda',dtype=DT)
            read=[]
            for j,arm in enumerate(names):
                if arm in ('full','all2') or (self.pre and arm=='decode') or (not self.pre and arm=='prefill'):
                    read.append(z);continue
                ids=self.ids[i][arm];read.append(ids.numel())
                bias[j,:,:,:z]=-torch.inf
                bias[j,:,:,ids]=math.log(z/ids.numel()) if arm=='boost' else 0.
            self.hist.append(read);mask=t.mk_mask(1,L,K.size(2),[])+bias
        return t.ORIG(mod,q,K,V,mask,**kw)
@torch.inference_mode()
def main():
    job,bank,qs,style=sys.argv[1:];d=Path(job);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),script=sha(__file__),engine=sha(t.__file__),argv=sys.argv))
    tk,net=t.init();st=time.time();rows=t.questions(qs);print('loaded')
    for j,u in enumerate(rows):
        f=Path(bank)/f"{u['index']:03d}_twelve.lkv"
        page=pr.File(f);rr=[]
        for x in u['qs']:
            c=Mix(page);ans,lg=t.forward(net,tk,page,t.suffix(tk,x['q'],style),names,c)
            assert ans['full']==ans['all2'] and torch.equal(lg[0],lg[-1])
            reads=dict(zip(names,map(sum,zip(*c.hist[:28]))))
            rr.append(dict(key=x['id'],output=ans,reads=reads,idxsha=hashlib.sha256(c.rank.cpu().numpy().tobytes()).hexdigest()))
        write(d/f'i{j:04d}.json',dict(id=u['id'],N=page.n,B=page.S,bytes=page.length,rows=rr,sha=sha(f)))
        print(j+1,round(time.time()-st,2))
    print('completed',len(rows))
if __name__=='__main__':main()
