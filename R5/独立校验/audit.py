"""CPU-only replay, single input CubeD.json. Output beside this script.
No R5 result is used. Run python -B audit.py
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
import json
import numpy as np
from screen import candidates, exchange_masks, logit_check

OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / 'R4' / 'scores' / 'CubeD.json'
DIGEST = '08afa895c092796be6d66f493ef0e2f582f0576be96072cc746eecfb5c0cd458'
seed = 20261228
n, k = 7, 3
masks = np.arange(1<<n)
bit = 1<<np.arange(n)
bits = (masks[:,None] & bit > 0).astype(int)
cut = masks[bits.sum(1)==k]
X = bits[cut]
pairs = list(combinations(range(n),2))
I,J = np.array(pairs).T
twos = bit[I]+bit[J]
R = np.eye(len(cut)) - X @ np.linalg.pinv(X)
U = X[:,I] * X[:,J]
C = R @ U
norm = (C*C).sum(0)
assert np.allclose(R@X,0)

def all_exchanges(pair):
    i,j = pair
    remain = set(range(n))-set(pair)
    for bg in combinations(sorted(remain), k-2):
        base = sum(1<<t for t in bg)
        for a,b in permutations(sorted(remain-set(bg)), 2):
            yield [base+(1<<u)+(1<<v) for u,v in [(i,j),(a,b),(i,a),(j,b)]]
swap = np.array([list(all_exchanges(p)) for p in pairs])
assert np.isin(swap,cut).all()

def beta(y):
    result = y[:,cut]@C / norm
    d = (y[:,swap] @ np.array([1,1,-1,-1]))
    np.testing.assert_allclose(result, d.mean(2), atol=1e-10)
    return result

def probes(y):
    a = y[:,bit] - y[:,:1]
    q = y[:,-1:] - y[:,127-bit]
    p = y[:,twos] - y[:,bit[I]] - y[:,bit[J]] + y[:,:1]
    h = y[:,-1:] - y[:,127-bit[I]] - y[:,127-bit[J]] + y[:,127-twos]
    return a,q,p,h

def splits(train):
    rng = np.random.default_rng(seed)
    chosen = np.argsort(rng.random((4096,32)),axis=1)[:,:train]
    W = np.eye(32)[chosen].mean(1)
    V = (1 - train*W)/(32-train)
    assert np.allclose(W*V, 0)
    return W,V

def choose_single(scores):
    return (scores[:,I]+scores[:,J]).argmax(1)

def choose_three(scores, joint):
    keep = np.argsort(-scores,axis=1,kind="stable").argsort(axis=1)<3
    return np.where(keep[:,I]&keep[:,J],joint,-np.inf).argmax(1)

def stress(y, higheval, z1, target, train):
    W,V = splits(train)
    a,q,p,h = probes(y)
    aq,qq,pq,hq = probes(higheval)
    overlap = probes(z1)[2]
    truth = V@target
    best = truth.argmax(1)
    def normed(x): return x / np.maximum(np.ptp(x,axis=1,keepdims=True),1.e-12)
    r = np.arange(len(W))
    group = {
        "positive_single": choose_single(W@a),
        "positive_top3": choose_three(W@a,W@p),
        "single_logit_overlap": (W@overlap).argmax(1),
        "single_logit_slice": (W@beta(z1)).argmax(1),
        "recovery": choose_single(W@q),
        "recovery_norm": choose_single(W@normed(q)),
        "recovery_top3": choose_three(W@q,W@h),
        "opposite_difference": choose_single(W@(q-a)),
        "recovery_top3_high_ref": choose_three(W@qq,W@hq),
        "all_21_high_pairs": (W@p).argmax(1),
        "all_21_low_pairs": (W@h).argmax(1),
    }
    obj = dict(n_splits=len(W), train=train, pool=32, voters=dict())
    obj["test_target"]=dict(Counter(str(pairs[t]) for t in best))
    for name, pred in group.items():
        joint = ((W@h)[r,pred] if name.startswith("recovery") else None)
        if name=="recovery_top3_high_ref": joint=(W@hq)[r,pred]
        entry = dict(hit=float(np.mean(pred==best)),
                     held_mean_beta=float(np.mean(truth[r,pred])))
        if joint is not None:
            entry["no_positive"]=float(np.mean(joint<=0))
            entry["positive_and_hit"]=float(np.mean((joint>0)&(pred==best)))
        obj["voters"][name]=entry
    # Screening gains need not translate into better layout choices.
    costs = (W@a)@X.T
    pred = group["recovery_top3"]
    excluded = (U[:,pred].T==1)&((W@h)[r,pred,None]>0)
    before = costs.argmin(1)
    after = np.where(excluded,np.inf,costs).argmin(1)
    held = V@y[:,cut]
    obj["layout"]=dict(changed=int(np.sum(before!=after)),
        before=float(held[r,before].mean()),after=float(held[r,after].mean()),
        fixed_7=float(held[:,np.where(cut==7)[0][0]].mean()))
    return obj

def subcube(y, keep_n, budget, dominant):
    rows=[]
    for free in combinations(range(n),keep_n):
        fixed=np.setdiff1d(np.arange(n),free)
        for cfg in product([0,1], repeat=len(fixed)):
            base=int(np.dot(cfg,bit[fixed]))
            sat=base+int(bit[list(free)].sum())
            ii,jj=np.array(list(combinations(range(keep_n),2))).T
            i,j=np.array(free)[ii],np.array(free)[jj]
            ids=masks[(bits[:,list(free)].sum(1)==budget)&((masks&sum(bit[fixed]))==base)]
            f=bits[ids][:,list(free)]
            w=f[:,ii]*f[:,jj]
            orth=np.eye(len(f))-f@np.linalg.pinv(f)
            c=orth@w
            residual=y[ids]@orth
            b=(residual@c)/(c*c).sum(0)
            t=b.argmax()
            eng=np.sum(c[:,t]**2)*b[t]**2/max(np.sum(residual**2),1.e-14)
            a=y[base+bit[list(free)]]-y[base]
            q=y[sat]-y[sat-bit[list(free)]]
            h=y[sat]-y[sat-bit[i]]-y[sat-bit[j]]+y[sat-bit[i]-bit[j]]
            p=y[base]-y[base+bit[i]]-y[base+bit[j]]+y[base+bit[i]+bit[j]]
            keys=np.array([i,j]).T.tolist()
            def rank(u,g):
                pick=np.argsort(-u).argsort()<3
                return [(u[ii]+u[jj]).argmax(),np.where(pick[ii]&pick[jj],g,-np.inf).argmax()]
            pred=[*rank(a,p),*rank(q,h),*rank(q-a,h)]
            rows.append(dict(fixed=fixed.tolist(),cfg=cfg,has_both=set(dominant).issubset(free),
                   expected=keys[t],beta=float(b[t]),energy_share=float(eng),
                   hit=[bool(v==t) for v in pred],pred=[keys[v] for v in pred],
                   q2_check=float(h[pred[2]]),q3_check=float(h[pred[3]])))
    out = dict(key_order=["single2","single3","recovery2","recovery3","diff2","diff3"])
    for grp in [True,False]:
        sel=[r for r in rows if r["has_both"]==grp]
        out[str(grp)]=dict(count=len(sel), hits=np.sum([r["hit"] for r in sel],axis=0).tolist(),
            mean_energy=float(np.mean([r["energy_share"] for r in sel])),
            median_beta=float(np.median([r["beta"] for r in sel])),
            positive_check=sum(r["q3_check"]>0 for r in sel))
    if keep_n==6: out["cases"]=rows
    return out

def interval(x):
    draws=np.random.default_rng(seed).choice(len(x),(8192,len(x)))
    return dict(mean=float(x.mean()), positive=int(np.sum(x>0)),
                bootstrap95=np.quantile(x[draws].mean(1),[.025,.975]).tolist())

def examine(items,mode):
    def get(key):
        def one(x):
            if mode=="first": return x[0]
            if mode=="rest": return x[1:].mean(0)
            return x.mean(0)
        return np.stack([one(np.array(row['tables'][key])) for row in items])
    y,H,z1,z2,dis=[get(k) for k in ("kl","kl_high","z1","z2","agree")]
    dis=1-dis
    a,q,p,h=probes(y)
    score=beta(y)
    best=score.mean(0).argmax()
    chosen=pairs[best]
    overlap=probes(z1)[2]
    np.testing.assert_allclose(y[:,np.r_[0,bit]],z1[:,np.r_[0,bit]],atol=2e-5)
    if mode=="first":
        faces=np.stack([row["faces"] for row in items]).reshape(len(items),21,32,5)
        np.testing.assert_allclose(faces[:,:,0,2],overlap,atol=2e-5)
        np.testing.assert_allclose(faces[:,:,0,0],p,atol=2e-5)
        np.testing.assert_allclose(faces[:,:,-1,0],h,atol=2e-5)
    out=dict(anchor_single=a.mean(0).tolist(),recovery=q.mean(0).tolist(),
             difference=(q-a).mean(0).tolist(),pairs=[])
    for w in [2,3]:
        calls=[]
        def lookup(t):
            calls.append(t)
            return y[:,t]
        pred=candidates(lookup,n,w)
        assert len(calls)==n+1+w*(w-1)//2 and set(calls).isdisjoint(cut)
        out[f"n_plus_{w*(w-1)//2+1}"]=dict(calls=calls,result=pred)
    bs={name:beta(val) for name,val in zip(("target","z1","z2","high","disagree"),(y,z1,z2,H,dis))}
    for l,edge in enumerate(pairs):
        swaps=y[:,swap[l]]@np.array([1,1,-1,-1])
        entry=dict(pair=edge,anchor_delta=float(p[:,l].mean()),
            overlap=float(overlap[:,l].mean()), forward=float((p[:,l]-overlap[:,l]).mean()),
            recovery_delta=float(h[:,l].mean()), swap_min=float(swaps.mean(0).min()),
            swap_max=float(swaps.mean(0).max()), swap_pos=int(np.sum(swaps.mean(0)>0)),
            beta={name:float(val[:,l].mean()) for name,val in bs.items()})
        if mode=="first":
            entry["all_faces_first"]=faces[:,l].mean((0,1)).tolist()
        out["pairs"].append(entry)
    out["dominant"]=dict(pair=chosen,anchor=interval(p[:,best]),recovery=interval(h[:,best]),
           overlap=interval(overlap[:,best]),forward=interval((p-overlap)[:,best]),
           beta=interval(score[:,best]),beta_z1=interval(bs["z1"][:,best]),
           beta_increment=interval((score-bs["z1"])[:,best]),
           beta_disagree=interval(bs["disagree"][:,best]))
    out["cells"]={}
    for s,t in product([0,1],repeat=2):
        ids=cut[(X[:,chosen[0]]==s)&(X[:,chosen[1]]==t)]
        out["cells"][str(s)+str(t)]=dict(count=len(ids),kl=float(y[:,ids].mean()),
                                                  disagree=float(dis[:,ids].mean()))
    out["layout"]=dict(mask_by_a=int(cut[(a.mean(0)@X.T).argmin()]),
                        mask_by_q=int(cut[(q.mean(0)@X.T).argmin()]),
                        mask7=float(y[:,7].mean()),best=int(cut[y[:,cut].mean(0).argmin()]),
                        best_mean=float(y[:,cut].mean(0).min()),
                        by_page=float(y[:,cut].min(1).mean()),
                        five_worst=cut[np.argsort(y[:,cut].mean(0))[-5:]].tolist())
    out["splits"]=[stress(y,H,z1,score,size) for size in [4,8,12,16]]
    out["subcubes"]={str((dim,low)):subcube(y.mean(0),dim,low,chosen)
                         for dim,low in [(6,3),(5,2)]}
    return out

def tests():
    rng=np.random.default_rng(seed)
    check=logit_check(*rng.normal(size=(5,12,19)))
    assert np.max(np.abs(check["cosine"]))<1+1.e-9
    for dim,low in [(7,3),(9,4)]:
        for pair in combinations(range(dim),2):
            order=rng.permutation(dim)
            pair=tuple(sorted(int(v) for v in order[list(pair)]))
            g=rng.normal(size=dim)*.005
            def loss(code):
                v=np.array([(code>>t)&1 for t in range(dim)])
                return np.array([1+g@v+v[pair[0]]*v[pair[1]]])
            c=candidates(loss,dim,3)
            assert c["status"]=="candidate" and tuple(c["pair"])==pair
            assert all(x.bit_count()==low for x in exchange_masks(dim,low,pair,rng))
    # Counterexample. The high/low boundary probes of orders 0,1,2 are identical,
    # yet an interaction activated only at k thin blocks changes the best pair.
    add=.1+bits@(np.arange(n)*.01)
    winners=[]
    for edge in [0,9]:
        test=add.copy()
        test[cut]+=U[:,edge]
        assert np.allclose(probes(test[None,:])[3],0)
        assert np.allclose(probes(test[None,:])[2],0)
        winners.append(pairs[beta(test[None,:]).argmax()])
        assert winners[-1]==pairs[edge]
    return winners

def main():
    raw=SRC.read_bytes()
    assert sha256(raw).hexdigest()==DIGEST
    data=json.loads(raw)["items"]
    assert len(data)==len({r["src"] for r in data})==32
    assert all(r["history_match"] for r in data)
    samples=[dict(page=r["page"],qid=r["qid"],positions=len(r["tables"]["kl"])) for r in data]
    out=dict(source="R4/scores/CubeD.json",sha256=DIGEST,samples=samples,
             n_positions=sum(r["positions"] for r in samples),seed=seed,counterexample=tests())
    for mode in ["prefix","first","rest"]:
        obj=examine(data,mode)
        out[mode]=obj
        print(mode,obj["dominant"]["pair"],obj["dominant"]["beta"],obj["layout"])
        print("12-page splits",obj["splits"][2])
    (OUT/"audit.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
if __name__=="__main__":
    main()

