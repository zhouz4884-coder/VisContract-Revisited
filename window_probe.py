"""Keep both the number of open-address layers and the given query IDs fixed.
Counterfactual comparison, identical shapes and true current question scores. No tuning on the reserved set."""
from pathlib import Path
import sys,time,torch,hashlib
import thinstore as t
from bank import write,sha
SETS={'anchor':[],'front':[15,16,17,18],'middle':[19,20,21,22],'tail':[24,25,26,27],
      'step':[15,18,21,24],'every':[20,22,24,26],'odd':[21,23,25,27],
      'front8':list(range(15,23)),'tail8':list(range(20,28)),
      'step8':[15,17,19,20,22,24,26,27],'open':list(range(15,28)),'copy':[15,16,17,18]}
class W(t.Paths):
    def __init__(self,p):
        super().__init__(p,[(14,'all','new',p.B) for k in SETS])
        self.account=[0]*len(SETS)
        for i in range(28):
            self.groups[i]=[]
            for j,(k,w) in enumerate(SETS.items()):
                mode='all' if 7<=i<=14 else 'new' if i in w else 'static'
                amount=p.n if mode=='all' else p.B
                self.groups[i].append((mode,amount));self.account[j]+=amount
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        if self.pre and mod.layer_idx==14:
            assert torch.equal(q[0:1].expand_as(q),q)
        z=super().__call__(mod,q,k,v,attention_mask,**kw)
        if self.pre and mod.layer_idx==14:
            assert all(torch.equal(self.ids[0],vv) for vv in self.ids.values())
        return z
@torch.inference_mode()
def main():
    name,src,qs,style=sys.argv[1:]
    d=Path(name);d.mkdir(exist_ok=False)
    write(d/'env.json',dict(**t.env(),script=sha(__file__),engine=sha(t.__file__),argv=sys.argv,windows=SETS))
    tk,net=t.init();start=time.time();print('loaded')
    rows=t.questions(qs)
    for j,row in enumerate(rows):
        f=Path(src)/f"{row['index']:03d}_2g64.bin"
        page=t.Page(f);rr=[]
        for u in row['qs']:
            ctl=W(page);ans,x=t.forward(net,tk,page,t.suffix(tk,u['q'],style),list(SETS),ctl)
            assert torch.equal(x[1],x[-1]) and ans['front']==ans['copy']
            rr.append(dict(key=u['id'],output=ans,reads=dict(zip(SETS,ctl.account)),
                           id_hash=hashlib.sha256(ctl.ids[0].cpu().numpy().tobytes()).hexdigest()))
        write(d/f'i{j:04d}.json',dict(id=row['id'],index=j,sha=sha(f),N=page.n,B=page.B,bytes=page.length,rows=rr))
        print(j+1,round(time.time()-start,1),flush=True)
    print('completed',len(rows))
if __name__=='__main__':main()
