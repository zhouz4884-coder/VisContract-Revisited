from reg10 import *
import aa10
@torch.no_grad()
def run0(job,tag):
    d=Path(job);d.mkdir()
    torch.backends.cuda.matmul.allow_tf32=False
    m=make_model(tag)
    write(d/'env.json',dict(**stamp(m),config=m.net.config.text_config.to_dict(),source=inspect.getsource(type(m.lm.layers[m.rule['full'][0]].self_attn).forward),
            removed=archive.strip(m)))
    idx=list(dict.fromkeys([0]+W['spec'][tag]['legacy_differences'][:1]))
    for j in idx:
        p=enrich(base(m,j));t=clock()
        _,bags,files=reopen(tag,j,p)
        cap=int(W['spec'][tag]['initial']['1.25']['cap'])
        data={'J':{'ls':bags[str(cap)+'-old_ls'],'ip':bags[str(cap)+'-old_all']}}
        r=aa10.run_page(p,data,scope='private',legacy=True,probe=True,audit=True)
        write(d/f'probe{j}.json',dict(index=p.idx,j=j,src=p.src,a=r,seconds=clock()-t))
        print('probe',p.idx,round(clock()-t,2),flush=True)
    for j in range(24):
        t=clock();p=enrich(base(m,j));r=direct(p,None,j,m)
        r.update(sec=clock()-t,peak=torch.cuda.max_memory_allocated())
        write(d/f'i{j:04d}.json',r)
        print(j,p.idx,r['same'],r['kl_err'],round(r['sec'],2),flush=True)
        if j==3:print('4-page control',flush=True)
    print('completed',job)
if __name__=='__main__':run0(*sys.argv[1:])