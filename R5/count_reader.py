"""One-file decoder comparisons on the exact same bitstream. Never consult native references or another layout."""
from pathlib import Path
import sys,os,json,torch,time
import physical3 as pp,posterior
from physical3 import ad,t,b,fmt,sha,write
@torch.inference_mode()
def main():
    job,name,source,arm=sys.argv[1:5];d=Path(job);d.mkdir(exist_ok=False)
    source=Path(source);env=json.loads((source/'env.json').read_bytes())
    net,proc=ad.load(name)
    for key in ('vision_tower','visual','multi_modal_projector'):
        if hasattr(net.model,key):delattr(net.model,key)
        assert not hasattr(net.model,key)
    torch.cuda.empty_cache()
    me=ad.identity(net)
    for key in ('adapter','codec','cfg','weights','engine','revision','name'):assert me[key]==env[key]
    assert env['script']==sha(pp.__file__) and env['fmt']==sha(fmt.__file__)
    write(d/'env.json',dict(**me,argv=sys.argv,script=sha(__file__),source=sha(source/'env.json'),post=sha(posterior.__file__),
           prefix=sha(pp.__file__),arm=arm,visual_removed=True))
    st=time.time();paths=sorted(source.glob('p*/page.json'))
    assert len(paths)==168
    class Page(fmt.File):
        def read(self,i):
            kc,km,vc,vm=self.vals[i]
            if self.act=='plain':return super().read(i)
            c=b.unpack_codes(kc,2)
            a,r=km.index_select(1,torch.arange(c.size(1),device=c.device)//128).float().unbind(-1)
            if self.act=='count':
                K=posterior.count_mean(c,a,r)
            elif self.act=='naive':
                K=(a+r*(c.float()+.25*c.eq(0)-.25*c.eq(3))).to(b.DT)
            else:raise ValueError(self.act)
            return K,b.expand(vc,vm,2,128,False)
    for j,f in enumerate(paths):
        meta=json.loads(f.read_bytes());entry=meta['cost'][arm];key=entry.get('alias',arm)
        path=f.parent/(key+'.bin');assert sha(path)==entry['sha']
        page=Page(path);assert page.length==entry['bytes'] and list(page.ns)==entry['counts']
        assert page.L==net.L and page.pos==meta['pos'] and page.n==meta['N']
        rows=[]
        for u in meta['questions']:
            assert set(u)=={'tokens','qid'}
            tensor=torch.tensor([u['tokens']],device='cuda')
            out={}
            for tag in (['plain','naive','count'] if j in [0,71,72,167] else ['naive','count']):
                page.act=tag
                y,_=pp.answer(net,proc,page,tensor)
                if j==0:assert pp.answer(net,proc,page,tensor)[0]==y
                out[tag]=y
            rows.append(dict(qid=u['qid'],out=out))
        write(d/f'i{j:04d}.json',dict(src=meta['src'],index=meta['ordinal'],set=meta['tag'],rows=rows,
                     file=entry['sha'],bytes=entry['bytes'],N=meta['N'],layout=key))
        del page
        print(j+1,meta['tag'],round(time.time()-st,1),flush=True)
    print('completed',len(paths))
if __name__=='__main__':main()