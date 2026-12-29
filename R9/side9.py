"""Extra old-sample check after first 24, separate encoder and decoder, plus non-answer reference KL."""
from pathlib import Path
import torch,sys
import core9 as c,engine4 as e,c9math as h
import archive
from transport9 import configure
import replay9 as r
def plans():
    pool=c.read('SearchB/c54/final.json')['selected']
    selected={k:pool[k]for k in ('C0','CF','CC','CG','CH','CC2','CC2_K','CP','CS_best','CS_round1','old_read')}
    selected.update(Flip=c.read('primary9.json')['Flip'])
    selected.update(c.read('floors.json')['B']['54'])
    assert selected['floor_k']==selected['CS_round1']and selected['CC2']==selected['CS_best']
    return selected
@torch.no_grad()
def run(job,op,part,source=None):
    configure()
    m=e.Model('B');d=Path(job);d.mkdir(exist_ok=False);pp=plans()
    u={c.identity(v):v for v in pp.values()}
    env=dict(**c.stamp(m,__file__),plans=pp,split_name=part,side=c.digest('side_split.json'),mode=op)
    if op=='read':
        a=Path(source);origin=c.digest(a/'env.json')
        assert c.read(a/'env.json')['plans']==pp
        c.write(d/'env.json',dict(**env,from_hash=origin,removed=archive.strip(m)))
        r.answer(m,d,a,pp,part,'all')
    elif op=='write':
        c.write(d/'env.json',env)
        r.fill(m,part,u,d)
    else:
        assert op=='fixed'
        c.write(d/'env.json',env)
        for j,p in enumerate(c.pages(m,part)):
            t=c.cuda();rows=[]
            for seq in p.histories():
                x=torch.tensor([seq],device='cuda')
                z=h.forward(p,x,1)
                losses={k:float(h.loss(z,h.forward(p,x,1,v)))for k,v in u.items()}
                rows.append(dict(history=c.identity(seq),loss=losses))
            c.write(d/f'i{j:04d}.json',dict(src=p.src,index=p.idx,turns=rows,seconds=c.cuda()-t))
            print(j,p.idx,round(c.cuda()-t,1),flush=True)
    print('completed',len(c.SPLIT[part]))
if __name__=='__main__':run(*sys.argv[1:])