"""Technical audit selected after scoring: redo every nonzero tie sensitivity on the other card.
No labels. Compare replayed IDs, history, logits and local equal-move controls to locked files.
"""
from runmain import *
def independent(x,q,K,V,mask,scale,layer,owner,kind,typ,check=False):
    assert not check and typ==torch.float64
    p=x.d.p;s=p.s;e=p.start;n=e-s
    H,L,D=q.shape[1:];g=K.shape[1];z=q[0].double().reshape(g,H//g*L,D)
    def logits(u):return (z @ u[0].double().transpose(1,2)*scale).reshape(H,L,-1)
    st=logits(torch.cat([K[:,:,:s],K[:,:,e:]],2))+torch.cat([mask[0,:,:,:s],mask[0,:,:,e:]],-1).double()
    lk,hk=[logits(x.d.packs[a][owner][0][:,:,s:e]) for a in ['12','21']]
    act=hk if x.a.startswith('H') else lk
    px=act.softmax(-1)
    alpha=(act.logsumexp(2)-st.logsumexp(2)).sigmoid()
    def inv(q):
        j=torch.arange(n,device=q.device).expand(q.shape)
        return torch.empty_like(q).scatter_(2,q,j)
    def perms(h,l):
        return h.gather(2,inv(l))
    def order(v,flip=False):
        if flip:return n-1-v.flip(2).sort(stable=True,descending=True,dim=2).indices
        return v.sort(stable=True,descending=True,dim=2).indices
    def reassign(sigma):
        go=lambda p:p.gather(2,inv(sigma))
        back=lambda p:p.gather(2,sigma)
        # P maps the physical low-order source to the high-order destination.
        start=px if x.a[0]=='L' else back(px)
        fwd=go(start);reverse=back(start)
        proposed={'LLH':fwd,'LLI':reverse,'HHL':start,'HHI':reverse}[x.a]
        return proposed,start,fwd,reverse
    hl,ll=order(hk),order(lk)
    init=perms(hl,ll)
    std,start,true,other=reassign(init)
    if kind=='scatter':
        match=std
        low,high=order(lk,True),order(hk,True)
    else:
        low=order(lk,kind in ('reverse','reverseL'))
        high=order(hk,kind in ('reverse','reverseH'))
        match=reassign(perms(high,low))[0]
    # Compare the two policies on identical states, irrespective of later free-history splits.
    d1=(true-start).abs()
    d2=(other-start).abs()
    err=(d1-d2.gather(2,inv(init))).abs().amax()
    hook.peak(x,'equal_perturbation_max_error',err)
    def moved(a,b):
        return ((a-b).abs().sum(2)*alpha/2).sum()
    if kind=='scatter':
        for name,sigma in [('L',perms(hl,low)),('H',perms(high,ll)),('both',perms(high,low))]:
            replacement,st1,target,rv=reassign(sigma)
            hook.acc(x,'counter_'+name,torch.stack([moved(st1,start),moved(target,true),moved(rv,other),moved(replacement,std),moved(start,true)]))
    def project(v):
        return (v.reshape(g,H//g*L,n)@V[0,:,s:e].double()).reshape(H,L,D)
    return alpha[...,None]*(project(match)-project(px))
@torch.no_grad()
def launch(model,side):
    tag=model[0]
    folder=Z/'replayed'/side/tag
    assert not folder.exists()
    m,meta=env(tag);write(folder/'env.json',meta)
    sel=read(Z/'technical_replay.json')[tag]
    ref=read(Z/'main.receipt.json')['rows'][tag]
    hook.read=independent
    nums=[]
    for ij,data in sel.items():
        j=int(ij)
        if tag=='Q'and side!=str(1-j//24):continue
        loc=Z/ref[ij]['file']
        assert sha(loc)==ref[ij]['sha']
        assert meta['device']!=read(loc.parent/'env.json')['device']
        olds=read(loc)
        d=open_page(m,j,False)
        for arm,sides in data.items():
            for mode in ['base']+sides:
                kind={'base':'scatter','L':'reverseL','H':'reverseH','both':'reverse'}[mode]
                old=olds['arms'][arm] if mode=='base' else olds['ties'][arm+'.'+mode]['rec']
                begin=r.clock()
                rec,z=hook.gen(d,arm,method=kind)
                histcheck(d,rec)
                equal=compare(old,rec)
                assert rec['checks']['equal_perturbation_max_error']<1e-12
                assert rec['checks']['teacher_only']['equal_perturbation_max_error']<1e-12
                node=dict(model=tag,j=j,arm=arm,mode=mode,elapsed=r.clock()-begin,same=equal,checks=rec['checks'])
                nums.append(node)
                print('replay',tag,j,arm,mode,all(equal.values()),round(node['elapsed'],1),flush=True)
        del d
    write(folder/'summary.json',dict(rows=nums,all_identical=all(all(t['same'].values())for t in nums)))
if __name__=='__main__':launch(*sys.argv[1:])