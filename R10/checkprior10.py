"""Recheck the historic CF menu at original batch one. No choice for deployment is changed."""
from risk10 import *
import archive
@torch.no_grad()
def run(job):
    torch.backends.cuda.matmul.allow_tf32=False
    d=Path(job);d.mkdir()
    m=make_model('B');archive.strip(m)
    menu=rd(safe('R9/Fit/c54/meta.json'))['menu']
    write(d/'env.json',dict(**stamp(m),menu=menu))
    for j in range(12):
        t=clock()
        old=rd(safe(f'R9/Fit/c54/page{j:02d}.json'))
        new=rd(f'RiskB/i{j:04d}.json')
        p,x,T,zf,cap=readcal('CalB',m,j)
        assert old['xhash']==H(np.array(x,dtype='<i8').tobytes())and old['src']==p.src==new['src']and T==old['T']
        truth=ready(rows(p,[(p.start,p.full)]),x,T)[0];assert torch.equal(zf,truth)
        data=[];sh=Shelf(p);du=[]
        for i,opts in enumerate(menu):
            for k,action in enumerate(opts):
                table=p.full.copy()
                table[i]=tuple(sh.col(i,l,n,'LS')for l,n in enumerate(action))
                scores=ready(rows(p,[(p.start,table)]),x,T)[0];kl=loss(zf,scores).tolist()
                past=old['raw'][i]['CF_D'][k]
                v=new['risk']['CF'];batched=v['tokens'][v['ids']['LS'][i][dp.ACTIONS.index(tuple(action))]]
                data.append(dict(i=i,action=action,old=past,solo=kl,batch=batched))
                du.extend(abs(a-b)for a,b in zip(kl,past))
        write(d/f'i{j:04d}.json',dict(page=j,src=p.src,n=len(data),peak=torch.cuda.max_memory_allocated(),sec=clock()-t,values=data,max_legacy=max(du)))
        print(j,len(data),max(du),flush=True)
    print('completed')
if __name__=='__main__':run(sys.argv[1])