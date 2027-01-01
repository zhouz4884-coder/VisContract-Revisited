"""Post-hoc donor factorization to understand the Unrel control, no truth file in this process."""
from run16 import *
from loader import load as normal
from loader_L import load as third
NAMES=['native','symbol','person','both','foreign','foreign_swap','constant']
def run_ex(t):
    m=(third if t=='L'else normal)(t); e=Engine(m)
    e.sel,tables=setup(t);panel=Path('out/formal_'+t+'/dev_text')
    dest=Path('private/factor_'+t);dest.mkdir(exist_ok=True)
    groups=panels('dev');deep=layerset(groups)
    keys=[k for k in groups if k[0]in deep]
    stamp=time.monotonic()
    for ix,k in enumerate(keys):
        file=dest/('_'.join(k)+'.json')
        if file.exists():continue
        items=groups[k];o=render(m.proc,t,items,'text')
        e.set(o,items)
        n=e.prefix();old=read(panel/'main'/file.name)
        lo,hi=o['p']; start,_=o['v']
        fr=o['focus_rows']
        names=[o['pname'][i] for i in fr]
        ids=[o['pbox'][i] for i in fr]
        mirror=o['mirror']
        def reorder(data,pair):
            z=data.clone()
            z[:,pair]=data[:,pair[::-1]]
            return z
        def encode(z):
            assert torch.equal(z[:,start:],o['prefix'][:,start:])
            e.set(dict(o,prefix=z),items);c=e.prefix();e.set(o,items)
            return c
        swapped=reorder(o['prefix'],names)
        assert torch.equal(reorder(o['prefix'],ids),o['prefix'][mirror])
        assert torch.equal(reorder(swapped,ids),swapped[mirror])
        person=encode(swapped)
        foreign=render(m.proc,t,items,'unrelated')
        assert foreign['p']==o['p']
        other=encode(foreign['prefix'])
        blank=foreign['prefix'].clone()
        # Keep token count and box cues. Flatten identities to one existing control-row label.
        fixed=o['pbox'][next(i for i in range(4)if i not in fr)]
        blank[:,o['pbox']]=blank[:,fixed:fixed+1].clone()
        assert torch.equal(blank,blank[mirror])
        flat=encode(blank)
        data={}
        for lab,src in zip(NAMES,[n,take(n,mirror),person,take(person,mirror),other,take(other,mirror),flat]):
            mixstate,norm=masked_select(n,src,[0],o['code'])
            assert all(torch.equal(a[1],b[1]) for a,b in zip(n,mixstate))
            ck=e.ask(mixstate)
            z,tail=e.end(ck)
            rows=e.decode(z,tail)
            if lab in ('native','symbol'):
                test='N'if lab=='native'else'Kswap'
                ref=[v for v in old['obs']if v['arm']==test]
                assert len(ref)==4
                for i,(a,b)in enumerate(zip(rows,ref)):
                    assert b['id']==items[i]['id'] and a['tokens']==b['tokens'] and a['scores']==b['scores']
            data[lab]=dict(rows=rows,norm=norm.tolist())
        write(file,dict(ids=[x['id']for x in items],arms=data))
        if (ix+1)%8==0:print(t,ix+1,len(keys),round(time.monotonic()-stamp),flush=True)
    write(Path('formal')/('factor_'+t+'.json'),dict(files=len(keys),sha=sha(__file__),time=time.monotonic()-stamp))
if __name__=='__main__':
    with torch.no_grad():run_ex(sys.argv[1])
