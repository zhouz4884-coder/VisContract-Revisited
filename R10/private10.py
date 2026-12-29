from reg10 import *
import aa10
@torch.no_grad()
def run0(job,tag,lo='0',hi='24'):
    d=Path(job);d.mkdir()
    torch.backends.cuda.matmul.allow_tf32=False
    m=make_model(tag);write(d/'env.json',dict(**stamp(m),removed=archive.strip(m)))
    for j in range(int(lo),int(hi)):
        t0=clock()
        p=enrich(base(m,j));_,a,f=reopen(tag,j,p);cp=str(W['spec'][tag]['initial']['1.25']['cap'])
        pk=dict(J=dict(ls=a[cp+'-old_ls'],ip=a[cp+'-old_all']))
        a=aa10.run_page(p,pk,scope='private',legacy=True,audit=j==0 or j in W['spec'][tag]['legacy_differences'][:1])
        prior=rd(safe('R9/'+('Partition9'if tag=='B'else'Part'+tag)+f'/i{j:04d}.json'))
        assert p.src==prior['src']
        reg={k:[y.get(n)==prior['answers'][k][n]for n in ('first','own')]for k,y in a['legacy']['answers'].items()if k in prior['answers']}
        dt=clock()-t0
        write(d/f'i{j:04d}.json',dict(j=j,index=p.idx,src=p.src,qids=p.meta['qids'],files=f,a=a,reg=reg,sec=dt,peak=torch.cuda.max_memory_allocated()))
        print(j,p.idx,len(reg),sum(all(y)for y in reg.values()),round(dt,1),flush=True)
    print('completed',job)
if __name__=='__main__':run0(*sys.argv[1:])