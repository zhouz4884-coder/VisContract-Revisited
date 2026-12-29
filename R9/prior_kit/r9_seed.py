"""Offline R9 starting point. Python 3.9+ and NumPy. No GPU, images or true answers.

python r9_seed.py --repo /path/to/VisContract-Revisited --out /new/directory
python r9_seed.py --test

The exported plans are counterfactual calibration choices, not measured accuracies.
Options are (K bits,V bits), 1..5, K outermost. Costs are integer payload units.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np

OPTIONS = tuple(itertools.product(range(1, 6), repeat=2))
NAMES = ("B", "E", "N", "M")


def solve_star(width, cap, options, unary, center=None, cross=None):
    """Return (objective, tuple of option indices) with EXACT cap.

    unary[s][j] is a signed cost. Optional cross[s][j,h] is the signed term
    between non-center s in option j and center in h. Absent edges cost zero.
    Lexicographic tie breaking. No per-source dominance pruning across contexts.
    """
    width = tuple(int(x) for x in width)
    n = len(width)
    if len(options)!=n or len(unary)!=n or not n or min(width)<=0:
        raise ValueError("incompatible arrays")
    if center is not None and not (0<=center<n):
        raise ValueError("invalid center")
    cross = {} if cross is None else cross
    if any(k not in range(n) or k==center or center is None for k in cross):
        raise ValueError("bad edge")
    unary = [np.asarray(x,dtype=float) for x in unary]
    for s in range(n):
        if unary[s].shape!=(len(options[s]),) or not np.isfinite(unary[s]).all():
            raise ValueError("invalid unary")
        if s in cross and (np.shape(cross[s])!=(len(options[s]),len(options[center]))
                           or not np.isfinite(cross[s]).all()):
            raise ValueError("invalid edge")
    best = None
    for h in ([None] if center is None else range(len(options[center]))):
        dp = {0:(0.,())}
        for s,w in enumerate(width):
            by_price = {}
            for j,(k,v) in enumerate(options[s]):
                if s==center and j!=h:
                    continue
                value = float(unary[s][j]) + (float(cross[s][j,h]) if s in cross else 0.)
                b = w*(k+v)
                by_price[b] = min(by_price.get(b,(math.inf,0)),(value,j))
            step = {}
            for b,(cost,seq) in dp.items():
                for delta,(price,j) in by_price.items():
                    if b+delta>cap:
                        continue
                    item = cost+price,seq+(j,)
                    if b+delta not in step or item<step[b+delta]:
                        step[b+delta] = item
            dp=step
        if cap in dp and (best is None or dp[cap]<best):
            best=dp[cap]
    if best is None:
        raise ValueError("infeasible exact payload")
    return best


def mixed_read(m_uv, m_u0, m_0v, m_00):
    """Finite difference on the image-conditional output, for a single reader.
    Accepts Tensor or ndarray. Query donor and memory option are independent.
    """
    return (m_uv - m_u0) - (m_0v - m_00)


def fisher_control(fit, owner, center):
    """Demeaned cross-source Fisher alternative on the archived common probes.

    This is a competitor. It does not measure a directed query path.
    """
    p = np.stack([np.array(x["probe"],float)/math.sqrt(2*x["T"]) for x in fit["cal"]])
    o = np.array(owner)
    a = np.stack([p[:,o==s].sum(1) for s in range(int(o.max())+1)])
    a = a.reshape(len(a),-1,len(OPTIONS))
    ref = np.asarray(fit["risks"]["fisher"])
    if not np.allclose((a*a).mean(1),ref,rtol=1e-7,atol=1e-12):
        raise RuntimeError("archived Fisher axes do not match")
    # Exact star truncation of ||sum_s A_s(b_s)||^2 about the all-(1,1)
    # reference. Main-effects include the interaction with the reference sum.
    r = a[:,:,0].sum(0)
    delta = a-a[:,:,:1]
    unary = (delta**2+2*r[None,:,None]*delta).mean(1)
    edges = {s:2*delta[s].T@delta[center]/len(r) for s in range(len(a)) if s!=center}
    return unary,edges


def self_test():
    # Synthetic; enumerate feasible triples, signed terms, ties and missing edges.
    gen=np.random.default_rng(91228)
    options=[[(1,1),(1,2),(2,1),(2,2)]]*3
    for j in range(120):
        w=[1,2,1]
        c=j%3
        u=gen.integers(-3,4,(3,4))
        e={s:gen.integers(-3,4,(4,4)) for s in range(3) if s!=c and (s+j)%4}
        cap=8+j%9
        ans=solve_star(w,cap,options,u,c,e)
        expected=min((sum(u[s,i] for s,i in enumerate(idx))+
                      sum(z[idx[s],idx[c]] for s,z in e.items()),idx)
                     for idx in itertools.product(range(4),repeat=3)
                     if sum(w[s]*sum(options[s][i]) for s,i in enumerate(idx))==cap)
        assert ans==expected
    try:
        solve_star([1],1,[[(1,1)]],[[0]])
    except ValueError:
        pass
    else:
        raise AssertionError("infeasible rate accepted")
    # A two-key toy: probabilities of the value 1 equal sigmoid(q*k).
    f=lambda q,k:1./(1.+math.exp(-q*k))
    assert abs(mixed_read(f(2,2),f(2,1),f(1,2),f(1,1)))>1e-5
    assert mixed_read(f(2,2),f(2,1),f(2,2),f(2,1))==0
    print("PASS: 120 exact DP comparisons, infeasible cap, mixed-read checks.")


def emit(repo,out):
    results=[]
    plans={}
    for tag in NAMES:
        file=repo/"R8"/"results"/f"Low{tag}.json"
        data=file.read_bytes()
        env=json.loads(data)["env"]
        f=env["fit"]
        prior=env["prior"]
        assert env["key"]==tag and len(f["cal"])==12
        price=np.array(prior["price"],int)
        w=(price//price.min()).tolist()
        assert np.all(np.array(w)*price.min()==price)
        S=prior["sources"]["global"][-1]
        opts=[OPTIONS]*len(w)
        F,E=fisher_control(f,prior["owner"],S)
        plans[tag]={"sha256":hashlib.sha256(data).hexdigest(),"price":price.tolist(),
                    "center":S,"weight":w,"budget":{}}
        for rate in (2.,1.5,1.25):
            cap=int(2*rate*sum(w))
            assert cap==2*rate*sum(w)
            group={}
            for name in ("joint_rate","response","fisher","separate","fisher_star"):
                vals,idx=(solve_star(w,cap,opts,F,S,E) if name=="fisher_star"
                          else solve_star(w,cap,opts,f["risks"][name]))
                layout=[list(OPTIONS[j]) for j in idx]
                if rate==2 and name!="fisher_star":
                    assert layout==f["layouts"][name],(tag,name)
                group[name]=layout
            group["joint_K"]=[x[::-1] for x in group["joint_rate"]]
            plans[tag]["budget"][str(rate)]={"cap":cap,"pairs":group}
            for name,x in group.items():
                assert sum(q*sum(z) for q,z in zip(w,x))==cap
                k1=sum(t[0]==1 for t in x)
                v1=sum(t[1]==1 for t in x)
                diff=sum(t!=o for t,o in zip(x,group["joint_rate"]))
                results.append([tag,rate,name,len(w),k1,v1,*x[S],diff,cap])
                if name=="joint_rate":
                    print(tag,rate,"1-bit K sources",k1,"/",len(w),"shared global",x[S])
    out.mkdir(parents=True,exist_ok=False)
    (out/"calibration_plans.json").write_text(json.dumps(plans,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (out/"summary.csv").open("w",encoding="utf-8",newline="") as fh:
        writer=csv.writer(fh)
        writer.writerow(["tag","net_bits","method","n_sources","K1_sources","V1_sources",
                         "shared_K","shared_V","different_sources_from_joint","payload_units"])
        writer.writerows(results)
    print("PASS: 16 archived 2-bit layouts matched. No new inference.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.test:
        self_test()
    if args.repo and args.out:
        emit(args.repo,args.out)
    elif not args.test or args.repo or args.out:
        parser.error("supply --test or --repo PATH --out NEW_DIRECTORY")
