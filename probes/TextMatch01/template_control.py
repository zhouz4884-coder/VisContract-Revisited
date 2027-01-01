"""Freeze one candidate-offset template on the first eight development prefixes.
Compare row-aligned vs digit-aligned transfer and current-prefix correction, layer 16 only.
"""
from patch import cases
from setup_model import *
import transfer
orig=q2.eager_attention_forward
def evaluate(group,qs,d0,prior=None,order=None):
    samples=[]
    for (p,v),o in zip(group,order):
        ptext=''.join(f'Box {i+1} belongs to {qs[p.index(i)]}.\n'for i in range(4))
        vtext=''.join(f'Box {i+1} has code {v[i]+d0}.\n' for i in o)
        samples.append(ids(intro+ptext+vtext))
    x=torch.tensor(samples)
    assert x.shape==(8,92)
    qe=rows([ask(f'What is the code of the box belonging to {l}?') for l in qs])
    y=torch.tensor([[v[i]for i in p]for p,v in group])
    keys=torch.tensor([ids(str(d0+i))[0]for i in range(4)])
    c=torch.tensor([66,74,82,90])
    val=torch.tensor([[v[i] for i in o]for (_,v),o in zip(group,order)])
    assert torch.equal(keys[val],x[:,c])
    qb=qe.repeat(8,1)
    cache=run(qb[:,:-1],fan(run(x,native=True)),native=True)
    def last():
        return run(qb[:,-1:],cache,score=True,native=True)
    def change(mod,q,k,v,mask,**kw):
        nonlocal col
        output,w=orig(mod,q,k,v,mask,**kw)
        if mod.layer_idx!=16:return output,w
        K=k.repeat_interleave(mod.num_key_value_groups,1)[:,:,c]
        V=v.repeat_interleave(mod.num_key_value_groups,1)[:,:,c]
        L=((q.double()@K.double().transpose(-1,-2))*mod.scaling).squeeze(2).unflatten(0,(8,4))
        col=L.mean(1);col=col-col.mean(-1,keepdim=True)
        if mode=='base':return output,w
        if mode=='row':B=prior[0].expand_as(col)
        elif mode=='value':B=prior[1].expand_as(col).gather(-1,val[:,None,:].expand_as(col))
        elif mode=='current':B=col
        else:raise ValueError(mode)
        W=w[:,:,0,c].double()
        adj=(L-B[:,None]).flatten(0,1).softmax(-1)*W.sum(-1,keepdim=True)
        assert float((adj.sum(-1)-W.sum(-1)).abs().max())<1.e-12
        delta=((adj-W).unsqueeze(-2)@V.double()).squeeze(2)
        return output+delta.float()[:,None],w
    col=None
    out={}
    for mode in ['base','current','row','value']:
        q2.eager_attention_forward=change
        try:z=last()
        finally:q2.eager_attention_forward=orig
        assert col is not None
        if prior is None:
            dindex=val.argsort(-1)[:,None,:].expand_as(col)
            return col.mean(0,keepdim=True),col.gather(-1,dindex).mean(0,keepdim=True)
        out[mode]=dict(pred=z.argmax(1).reshape(8,4).numpy(),
            correct=(z.argmax(1).reshape(8,4)==keys[y]).numpy(),choice=(z[:,keys].argmax(1).reshape(8,4)==y).numpy())
    return out
if __name__=='__main__':
    path=Path(sys.argv[1]);result={}
    simple=[list(range(4)) for _ in range(24)]
    prior=evaluate(cases[:8],'ABCD',5,order=simple)
    for name in ('natural','replica_sorted','replica_opposite','replica_independent'):
        rep=name!='natural'
        cs=transfer.pairs if rep else cases[8:32]
        test=transfer.order if name.endswith('independent') else ([list(range(3,-1,-1))]*24 if name.endswith('opposite') else simple)
        chunks=[evaluate(cs[j:j+8],'WXYZ'if rep else 'ABCD',6 if rep else 5,prior,test[j:j+8])for j in range(0,24,8)]
        ref=json.loads((path/(name+'.json')).read_bytes())
        for j,b in enumerate(chunks):
            for k,m in [('base','base'),('current','center')]:
                assert b[k]['pred'].ravel().tolist()==ref[j]['runs'][m]['token']
        result[name]={}
        for mode in chunks[0]:
            hit=np.concatenate([a[mode]['correct']for a in chunks])
            raw=np.concatenate([a['base']['correct']for a in chunks])
            choice=np.concatenate([a[mode]['choice']for a in chunks])
            result[name][mode]=dict(full=int(hit.sum()),choice=int(choice.sum()),corrected=int((hit&~raw).sum()),broken=int((raw&~hit).sum()))
        print(name,result[name],flush=True)
    put(path/'template_aggregate.json',result)
