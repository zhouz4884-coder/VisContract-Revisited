"""Fixed global-layer layout, same-price controls and independent single-layer diagnostics."""
import torch,math,json,numpy as np
import scan,adapters3 as ad,store_format as fmt,row_solver
from adapters3 import t,b,a,sha,write
def calibrate(net,proc):
    assert net.name_r5=='gemma' and net.L==34
    L=34;net.group=1;net.G=L;rows=[];hashes=[]
    for r in ad.iterate('cal',0,12):
        u=scan.pre(net,proc,r,4,False)
        n=u['n'];m=u['m'];T=len(u['ctl']['teacher'])
        assert n==256 and m==16
        vec=[];base=None
        for i in range(0,L,9):
            items=[(str(k),1<<k)for k in range(i,min(i+9,L))]
            plan=[('bf',0),('full',0)]+items+[('pad',0)]*(9-len(items))+[('dup',0)]
            z=ad.forward(net,u['pos'],u['inputs'],scan.Ctrl(net,u,plan),len(plan),T)
            assert torch.equal(z[1],z[-1])
            if base is None:base=z[:2].clone()
            else:assert torch.equal(z[:2],base)
            lp=z.log_softmax(-1)
            high=(lp[1].exp()*(lp[1]-lp)).sum(-1).clamp_min(0).mean(1)
            vec.extend(high[2:2+len(items)].tolist())
        rows.append(vec);hashes.append(r['src'])
    c=np.mean(rows,0)/(n/m-1)
    assert len(c)==L and np.isfinite(c).all()
    full=[i for i,h in enumerate(net.config.text_config.layer_types)if h=='full_attention']
    assert full==[5,11,17,23,29]
    def binary(idx):return [n if i in idx else m for i in range(L)]
    chosen=sorted(map(int,np.argsort(-c,kind='stable')[:5]))
    H=net.config.text_config.num_key_value_heads;D=u['cache'][0][0].size(3)
    flat=fmt.width(n,H,D,L,1,L-5)
    root=row_solver.solve(c.tolist(),n,H,D,L-5)
    choices=dict(global5=binary(full),left=binary([k-1 for k in full]),last=binary(range(L-5,L)),
                 flat=[flat]*L,calibrated=binary(chosen),sqrt=root,all=[n]*L)
    costs={k:sum(fmt.nbytes(t,H,D)for t in v)for k,v in choices.items()}
    assert all(costs[k]<=costs['global5']for k in choices if k!='all')
    net.group,net.G=2,17
    return dict(N=n,H=H,D=D,calibration=hashes,loss=rows,c=c.tolist(),chosen=chosen,global_set=full,rows=choices,cost=costs,
            flat=flat,script=sha(__file__),solver=sha(row_solver.__file__),probe=sha(scan.__file__))
def emit(folder,cache,s,e,start,layout,styles):
    n=e-s
    assert n==layout['N']==256
    assert {tuple(k.shape[1::2])for k,v in cache}=={(layout['H'],layout['D'])}
    feature,eligible,_=a.feats(cache,s,e,torch.float32)
    # Tie all ranks to the usual 1/16 cutoff; the extra stop fixes the global low-budget uniform arm.
    cutoff=layout['flat'];maxn=max(r for k in styles for r in layout['rows'][k]if r<n)
    stops=sorted(set([16,cutoff,min(maxn,int(eligible.sum()))]))
    rank=a.block(feature,eligible,stops)
    keep=torch.ones(n,dtype=torch.bool,device=rank.device);keep[rank]=False
    rank=torch.cat([rank,torch.arange(n,device=rank.device)[keep]])
    assert len(rank)==rank.unique().numel()==n
    ordered={count:rank[:count].sort().values if count<n else None for count in set(t for k in styles for t in layout['rows'][k])}
    t2=t.times()
    out={};memo={};known={}
    for name in styles:
        ids=tuple(layout['rows'][name])
        if ids in known:
            key=known[ids];out[name]=dict(**out[key],alias=key);continue
        known[ids]=name;plan=[(str(m),ordered[m])for m in ids]
        out[name]=fmt.save(folder/(name+'.bin'),cache,s,e,start,plan,memo)
        assert out[name]['counts']==list(ids)
    assert all(out[k]['bytes']<=out['global5']['bytes']for k in out if k!='all')
    return out,t2