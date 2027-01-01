"""Single-site causal audit: final question row, all heads in one frozen layer.
Use four simultaneous queries per prefix. Prefixes, coordinates and scores are synthetic.
"""
from setup_model import *
from matching import details
import random
orig=q2.eager_attention_forward
questions=[ask('What is the code of the box belonging to '+letter+'? Choose one digit from 5, 6, 7, 8.')for letter in 'ABCD']
question=rows(questions)
F=questions[0]
D=list(permutations(range(4)))
rng=random.Random(16433)
cases=list(zip(rng.sample(D,24),rng.sample(D,24)))+list(zip(rng.sample(D,24),rng.sample(D,24)))
cases=list(dict.fromkeys(cases))
assert len(set(cases[:32]))==32
bridge='This record is kept for review.\n'*4
n=8
def spans(rows8,do_blank):
    global code_pos
    blocks=[table(''.join('ABCD'[p.index(i)] for i in range(4)),v,'1234','1234')for p,v in rows8]
    x=rows([p for p,v in blocks])
    y=rows([v for p,v in blocks])
    t=block(bridge,n)
    assert t.shape==x.shape
    for p,v in blocks:
        assert ids(intro+p+bridge+bridge+v+F)==ids(intro)+ids(p)+ids(bridge)*2+ids(v)+ids(F)
    u=len(ids(intro));a=u+x.shape[1];b=a+t.shape[1];c=b+t.shape[1]
    code_pos=torch.where((y[0,:,None]==digits).any(-1))[0]+c
    assert code_pos.numel()==4
    assert torch.equal(y[:,code_pos-c],digits[torch.tensor([list(v)for p,v in rows8])])
    h=run(x,fan(run(block(intro,1)),n))
    l=run(t,h)
    w=run(t,l,[(u,a)]) # T2 sees T1, not P
    d=run(t,l,[(a,b)]) # T2 sees P, not T1
    va=tail(run(y,w,[(u,c)]),c)
    vb=tail(run(y,byrow(d,list(reversed(range(n)))),[(u,c)]),c)
    assert gap(va,vb)==0.
    pack={'direct':(w,[(a,c)]),'one':(d,[(u,b)]),'two':(w,[(u,b)])}
    if do_blank:
        l0=run(t,h,[(u,a)])
        null=run(t,l0,[(u,a)])
        # Source swap at matched slots after both bridges are frozen must not reach the question.
        pack['null']=(null,[(u,b)])
        swap=cat(byrow(h,list(reversed(range(n)))),tail(null,a))
        pack['sham']=(swap,[(u,b)])
    out={}
    for label,(ck,mask)in pack.items():
        cache=fan(cat(ck,va))
        qi=question.repeat(n,1)
        root=run(qi[:,:-1],cache,mask)
        out[label]=(root,mask)
    return out
def proc(c,mask,capture=None,j0=None,edit=None):
    meta={}
    def tap(mod,q,k,v,m,**kw):
        l=mod.layer_idx
        out,w=orig(mod,q,k,v,m,**kw)
        if capture is None and l!=j0:return out,w
        h=q.shape[1]
        def expand(z):return z.repeat_interleave(h//z.shape[1],1)
        K=expand(k)[:,:,code_pos]
        V=expand(v)[:,:,code_pos]
        assert q.shape[2]==1
        assert torch.equal(K,K[::4].repeat_interleave(4,0))
        assert torch.equal(V,V[::4].repeat_interleave(4,0))
        L=((q.double()@K.double().transpose(-1,-2))*mod.scaling).squeeze(2).unflatten(0,(n,4))
        W=w[:,:,0,code_pos].double()
        if capture is not None:
            capture[l]=(L,W.sum(-1).unflatten(0,(n,4)))
            return out,w
        k0,k2,mode=edit
        def mean(x):return x.mean(1,keepdim=True)
        def dev(x):return x-mean(x)
        assert torch.equal(L,k2)
        alt={'mean':mean(k0)+dev(k2),'dev':mean(k2)+dev(k0),'both':k0,
             'wrong':mean(k2)+dev(k0).roll(1,dims=1),'sham':k2,
             'neg':k2+mean(k2)-mean(k0),'center':dev(k2)}[mode]
        # Adding any column vector cannot move any cycle. Check all 20 on the actual four questions.
        if mode!='wrong':
            ref=k0 if mode in ('dev','both')else k2
            delta=alt-ref
            assert (delta-mean(delta)).abs().max()<1.e-9
            a0=details(ref.permute(0,2,1,3).numpy())[1]
            a1=details(alt.permute(0,2,1,3).numpy())[1]
            meta['gamma_drift']=float(np.max(np.abs(a0-a1)))
            assert meta['gamma_drift']<1e-9
        # Native attention weights times exp(delta logit); only redistribute existing mass.
        # Use scores for the few numerically zero probabilities, preserving exact sham.
        M=W.sum(-1,keepdim=True)
        if mode=='sham':W1=W
        else:W1=alt.flatten(0,1).softmax(-1)*M
        meta['mass_drift']=float((W1.sum(-1,keepdim=True)-M).abs().max())
        assert meta['mass_drift']<1e-12
        step=((W1-W).unsqueeze(-2)@V.double()).squeeze(-2).float()
        meta['output_delta']=float(mod.o_proj(step.flatten(1)).norm(dim=-1).mean())
        return out+step[:,None],w
    q2.eager_attention_forward=tap
    try:z=run(question.repeat(n,1)[:,-1:],c,mask,True)
    finally:q2.eager_attention_forward=orig
    score,valid=output(z)
    return z,dict(score=score,valid=valid,meta=meta,first=z.argmax(-1).numpy().reshape(n,4))
def save(path):
    start=time.monotonic()
    raw=[]
    for j in range(4):
        rows8=cases[n*j:n*j+n]
        pack=spans(rows8,True)
        store={};memo={};zs={}
        y=np.array([[v[i]for i in p]for p,v in rows8])
        for mode,inputs in pack.items():
            memo[mode]={}
            zs[mode],store[mode]=proc(*inputs,capture=memo[mode])
        assert torch.equal(zs['null'],zs['sham'])
        del store['sham']
        if j==0:
            # Outcome-blind layer selection on first 8. Expected mass redistributed in the two-hop condition.
            metrics=[]
            for l in range(24):
                l0,m0=memo['direct'][l]
                l2,m2=memo['two'][l]
                metrics.append(float((.5*(l0.softmax(-1)-l2.softmax(-1)).abs().sum(-1)*m2).mean()))
            sel=16 # fixed from the original prompt, not reselected here
            print('selected',sel,metrics[sel],flush=True)
        d0,m0=memo['direct'][sel];d2,m2=memo['two'][sel]
        for target,donor,ref in [('two',d0,d2),('direct',d2,d0)]:
            for m in ['sham','mean','dev','both','wrong','neg','center']:
                full,rr=proc(*pack[target],j0=sel,edit=(donor,ref,m))
                if m=='sham':
                    assert torch.equal(full,zs[target])
                    continue
                store[target+'_'+m]=rr
        # shared V cache, actual post-RoPE head logits, true row mapping for head-level measurement
        targetrow=np.array([p for p,v in rows8])
        raw.append(dict(y=y,layer=sel,runs=store,metrics=metrics,targetrow=targetrow,
                        mass=[m0.numpy(),m2.numpy()],logits=[d0.numpy(),d2.numpy()]))
        print('done',j,round(time.monotonic()-start,1),flush=True)
    put(Path(path)/'patch_fmt.json',raw)
if __name__=='__main__':save(sys.argv[1])
