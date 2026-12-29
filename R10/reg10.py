"""A0. No labels. Exact R9 sequence regression for the complete, original 17-slot layout."""
from base10 import *
import engine4 as e,torch,archive,low_archive as ar,struct,inspect
def kl(z):
    l=z.double().log_softmax(-1)
    return (l[0].exp()*(l[0]-l)).sum(-1)
def reopen(tag,j,p):
    assert j<24
    name='R9/Factor'+tag
    env=rd(safe(name+'/env.json'));r=rd(safe(name+f'/i{j:04d}.json'))
    assert p.idx==r['index'] and r['src']==p.src and r['qids']==p.meta['qids']
    assert env['weight_files']==p.model.env['weight_files']
    g={};files={};plans=env['plans']
    for k,v in plans.items():
        cap,suffix=k.split('-')
        layout,rule=suffix.split('_')
        ref=next(a for a in W['spec'][tag]['initial'].values()if a['cap']==int(cap))
        assert v==ref['J'if layout=='old'else'F']
        f=safe(name+f'/files/{p.idx}/{k}.bin')
        raw=f.read_bytes()
        assert H(raw)==r['files'][k]['sha']and len(raw)==r['files'][k]['bytes']
        meta=struct.unpack_from('<8i',raw)
        off=32+4*meta[2]
        assert all(struct.unpack_from('<5i',raw,off+i*20)[-2:]==tuple(z)for i,z in enumerate(v))
        g[k]=ar.parse(p.model,raw)
        files[k]=r['files'][k]
    return r,g,files
def direct(p,pk,j,m):
    old,stored,files=reopen(m.tag,j,p);K=['full']+list(stored)
    z=[(p.start,p.full)]+list(stored.values())+[(p.start,p.full)]*4;assert len(z)==17
    a,b=p.histories();assert old['hist']==[key(a),key(b)]
    ctrl=ar.replay(m,z)
    x,y=ctrl.answer_rows([a]*17)
    ctrl.maxlen=len(b);ctrl.padding=torch.zeros(17,dtype=torch.long,device='cuda')
    ctrl.padmask=torch.zeros((17,len(b)),dtype=e.DT,device='cuda')
    w=ctrl.forward(torch.tensor([b]*17,device='cuda'))[0][:,0]
    assert torch.equal(x[0],x[-1])and torch.equal(w[0],w[-1])
    more=[p.seq(1,r['text'])for r in y];_,ans=ctrl.answer_rows(more)
    l1=kl(x).tolist();l2=kl(w).tolist()
    rows={}
    for i,k in enumerate(K):
        u=old['answers'][k];current=dict(first=y[i],own=ans[i],history=key(more[i]),kl=[l1[i],l2[i]])
        current['same']=[u[q]==current[q]for q in ('first','own','history')]
        current['kl_err']=max(abs(a-b)for a,b in zip(current['kl'],u['kl']))
        rows[k]=current
    return dict(index=p.idx,src=p.src,qids=p.meta['qids'],files=files,hist=old['hist'],answers=rows,same=sum(all(r['same'])for r in rows.values()),kl_err=max(r['kl_err']for r in rows.values()))
@torch.no_grad()
def run(job,tag,part='all'):
    d=Path(job);d.mkdir();m=make_model(tag);conf=m.net.config.text_config.to_dict()
    att=m.lm.layers[m.rule['full'][0]].self_attn
    write(d/'env.json',dict(**stamp(m),config=conf,source=inspect.getsource(type(att).forward),removed=archive.strip(m)))
    ix=[0]+([W['spec'][tag]['legacy_differences'][0]]if W['spec'][tag]['legacy_differences'] else [])
    for j in range(24)if part=='all'else ix:
        t=clock();p=enrich(base(m,j));r=direct(p,None,j,m)
        r.update(sec=clock()-t,peak=torch.cuda.max_memory_allocated())
        write(d/f'i{j:04d}.json',r)
        print(j,p.idx,r['same'],r['kl_err'],round(r['sec'],2),flush=True)
    print('completed',job)
if __name__=='__main__':run(*sys.argv[1:])