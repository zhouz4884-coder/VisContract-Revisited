"""Preselected, independent, single-file comparisons. A process holds one compressed page at a time."""
import sys,torch,time
from pathlib import Path
import packed_read as pr,alc,thinstore as t
from bank import write,sha
@torch.inference_mode()
def main():
    name,lo,hi=sys.argv[1:]
    d=Path(name);d.mkdir(exist_ok=False)
    files={Path(x).name:sha(x) for x in [__file__,pr.__file__,alc.__file__,t.__file__]}
    write(d/'env.json',dict(**t.env(),argv=sys.argv,files=files,inputs=sha('text96.json')))
    q=t.questions('text96.json')
    tk,net=t.init();start=time.time()
    combos=[('m1',['route','fixed','all']),('long',['route']),('short',['route']),('m0',['all']),
            ('twelve',['all','route','no_bias']),('flat',['no_bias']),('full',['all'])]
    for j in range(int(lo),int(hi)):
        row=q[j];assert row['index']==j
        rr=[dict(key=k['id'],output={},reads={}) for k in row['qs']]
        inputs=[t.suffix(tk,a['q'],'text') for a in row['qs']]
        stamps={}
        for name,pols in combos:
            cf=name in ('m1','m0','short','long')
            path=Path('CF96' if cf else 'LB96')/f'{j:03d}_{name}.lkv'
            page=(alc.Vault if cf else pr.File)(path)
            run=alc.answer if cf else pr.get_answer
            stamps[name]=dict(sha=sha(path),bytes=page.length,N=page.n,S=page.S,counts=page.counts)
            if j==int(lo):page.verify()
            for kind in pols:
                for ix,ts in enumerate(inputs):
                    pred,lg,rows=run(net,tk,page,ts,kind)
                    if j==int(lo) and ix==0:
                        alt,l2,nt=run(net,tk,page,ts,kind,True)
                        assert torch.equal(lg,l2) and pred==alt and nt==rows
                    rr[ix]['output'][name+'-'+kind]=pred;rr[ix]['reads'][name+'-'+kind]=rows
            S=page.S;N=page.n;del page
        write(d/f'i{j:04d}.json',dict(id=row['id'],N=N,B=S,rows=rr,cost=stamps))
        print(j,round(time.time()-start,1))
    print('completed',int(hi)-int(lo))
if __name__=='__main__':main()
