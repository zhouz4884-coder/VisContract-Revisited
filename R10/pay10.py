"""Repeat all originally specified donor controls together, including unchanged anchors."""
from exec10 import *
import archive
@torch.no_grad()
def run(job,tag):
    d=Path(job);d.mkdir()
    torch.backends.cuda.matmul.allow_tf32=False;m=make_model(tag)
    name='Second'+tag
    write(d/'env.json',dict(**stamp(m),origin=digest(Path(name)/'env.json'),stripped=archive.strip(m)))
    for j in range(48):
        t=clock();p=enrich(base(m,j));src=Path(name);ref=rd(src/f'i{j:04d}.json')
        assert ref['src']==p.src and ref['hist']==list(map(key,p.histories()))
        files=ref['results']['1.25']['files'];memo={}
        pk={'full':(p.start,p.full)};receipt={}
        for k in ['J','addK','rest','F']:
            for g in ('LS','IP'):
                a=k+'_'+g;entry=files[a];x,logical=read_pk(m,entry,src/'files'/str(j),memo)
                location(p,x,logical);pk[a]=x;receipt[a]=entry
        for k in range(len(pk),17):pk['dup'+str(k)]=pk['full']
        answers,logs=basic(p,pk);assert answers['full']==answers['dup16']
        write(d/f'i{j:04d}.json',dict(j=j,idx=p.idx,src=p.src,qids=p.meta['qids'],files=receipt,answers=answers,log=logs,
            peak=torch.cuda.max_memory_allocated(),seconds=clock()-t))
        print(j,p.idx,logs['maxlen'],round(clock()-t,2),flush=True)
    print('completed',job)
if __name__=='__main__':run(*sys.argv[1:])