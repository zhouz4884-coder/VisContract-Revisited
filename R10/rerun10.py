"""Endpoint numerical retest. No scoring, no task-based case selection. Loads only previous, verified complete files."""
import archive,aa10_repair
from exec10 import *
@torch.no_grad()
def recover(job,tag,source,lo='0',hi='48'):
    torch.backends.cuda.matmul.allow_tf32=False
    d=Path(job);d.mkdir();src=Path(source);env=rd(src/'env.json')
    assert env['tag']==tag and env['allow']==digest('allow10.json')
    m=make_model(tag);write(d/'env.json',dict(**stamp(m),parent=source,base_hash=digest(src/'env.json'),removed=archive.strip(m),batch=1))
    for j in range(int(lo),int(hi)):
        torch.cuda.reset_peak_memory_stats()
        t=clock();z=rd(src/f'i{j:04d}.json')
        p=enrich(base(m,j))
        assert p.src==z['src']and p.idx==z['index']and z['hist']==list(map(key,p.histories()))
        results={};allow=j==0 or j in W['spec'][tag]['legacy_differences'][:1]
        for b in ['1.25','1.5']:
            if b=='1.5'and tag not in 'BM':continue
            memo={};packets={}
            for l in 'JF':
                packets[l]={}
                for g in ('ls','ip'):
                    ref=z['results'][b]['files'][l+'_'+g.upper()]
                    pk,logical=read_pk(m,ref,src/'files'/str(j),memo);location(p,pk,logical)
                    packets[l][g]=pk
            u=aa10_repair.run_page(p,packets,S=1,audit=allow)
            for l in 'JF':
                a=z['results'][b]['a']['layouts'][l]['answers']
                for k in ('0','1'):
                    new=u['layouts'][l]['answers']['native'+k]
                    assert all(a['solo'+k][p0]==new[p0]for p0 in ('first','own')),(j,b,k,l)
            results[b]=u
        sec=clock()-t
        write(d/f'i{j:04d}.json',dict(src=p.src,index=p.idx,j=j,qids=p.meta['qids'],hist=z['hist'],previous_record=digest(src/f'i{j:04d}.json'),results=results,sec=sec,peak=torch.cuda.max_memory_allocated()))
        print(j,p.idx,round(sec,2),torch.cuda.max_memory_allocated()>>20,flush=True)
    print('completed',job)
if __name__=='__main__':recover(*sys.argv[1:])