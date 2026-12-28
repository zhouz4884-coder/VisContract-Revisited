"""Device-independent bit layout tests for the optional corrected decoders."""
from pathlib import Path
import torch,ast,math
from types import SimpleNamespace
def extract(path,names,env):
    tree=ast.parse(Path(path).read_text(encoding='utf8'))
    funcs=[s for s in tree.body if isinstance(s,ast.FunctionDef) and s.name in names]
    assert len(funcs)==len(names)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),path,'exec'),env)
def main():
    torch.manual_seed(428)
    b={'torch':torch,'DT':torch.bfloat16}
    extract('../bank.py',['codec','pack_codes','unpack_codes'],b)
    post={'torch':torch,'math':math,'DT':torch.bfloat16,'b':SimpleNamespace(**b)}
    extract('posterior.py',['codes','count_mean','fitted','decode','stats','table'],post)
    p=SimpleNamespace(**post);count=0
    for n,d in [(1,96),(2,128),(7,128),(16,128),(128,128),(167,96),(273,256)]:
        for key in (True,False):
            x=torch.randn(2,n,d).bfloat16()
            if not key:x=x.transpose(1,2)
            if key:c,a,s=p.codes(x)
            else:
                blob,m0,code0=b['codec'](x.transpose(1,2),2,128,False)
                assert torch.equal(code0,b['unpack_codes'](blob,2))
                full=m0.index_select(2,torch.arange(d)//128)
                c=code0.transpose(1,2)
                a,s=full.transpose(1,2).float().unbind(-1)
                exact=x.float().transpose(1,2).split(128,dim=-1)
                lbound=torch.stack([w.amin(-1) for w in exact],-1)
                assert torch.equal(lbound.half(),m0[...,0])
            Y=p.count_mean(c,a,s)
            ref=c.float().clone()
            for j in range(0,x.size(1),128):
                y=ref[:,j:j+128,:]
                for i,coef in [(0,.25),(3,-.25)]:
                    flag=(c[:,j:j+128,:]==i);freq=flag.sum(1)
                    delta=coef*(1-1/freq.clamp_min(1).float())
                    y+=flag*delta[:,None]
            assert torch.equal(Y,(a+s*ref).bfloat16())
            q=p.table(p.stats(x,c,a,s))
            mu,var=p.decode(c,a,s,q)
            assert torch.isfinite(mu).all() and (var>=0).all()
            old=(x.float()-(a+c.float()*s)).square().mean()
            def fit(k):return (p.fitted(x.contiguous(),c.contiguous(),k).float()-x.float()).square().mean()
            assert fit(0)<=old+.0002 and fit(3)<=fit(0)+.0002
            count+=1
    print('minmax, V transpose, group remainder, affine LS',count,'cases')
if __name__=='__main__':main()