"""Exact integer allocation, Python 3.9+, standard library only.
solve(c, N, H, D, k) returns a list in the original block order.
Costs match store_format.nbytes for D=96,128,256. H and common layer
multiplicities cancel. No model or data access. Coefficients are finite
and treated as exact rationals of their input values. Nonpositive blocks
use the minimum, since adding rows cannot improve their contribution.
"""
from bisect import bisect_left
from math import gcd, isqrt, lcm
from operator import index
from fractions import Fraction

G = 128


def _weights(c):
    den = 1
    r = []
    for v in c:
        try:
            x,y = v.as_integer_ratio()
        except AttributeError:
            # Some numeric scalars (including older NumPy integer
            # versions) do not expose as_integer_ratio directly.
            try:
                x,y = index(v),1
            except TypeError:
                x,y = Fraction(v).as_integer_ratio()
        except (OverflowError, ValueError) as exc:
            raise ValueError("finite coefficients required") from exc
        x, y = int(x), int(y)
        if y < 1:
            raise ValueError("invalid coefficient")
        den = lcm(den,y)
        r.append((x,y))
    return [x*(den//y) for x,y in r], den


def _argmin(x, a, b, L, N):
    # Minimize floor(x/m)+a*m+b*ceil(m/G). Within a group the smooth
    # optimum is sqrt(x/a), while all complete group ends lie on a second
    # convex curve with minimum sqrt(x*G/(a*G+b)).
    u = isqrt(x//a)
    if u < L:
        return L
    v = min(N//G,isqrt(x//(G*(a*G+b)))) * G
    best, row = x//N + a*N + b*((N+127)//128), N
    for j in (L,v,v+G,u,u+1):
        if L<=j<=N:
            s=x//j+a*j+b*((j+127)//128)
            if s < best or (s==best and j<row):
                row,best=j,s
    return row


def _options(x, a, b, A, B, L, N, base, gap):
    # Exact strict quadratic inequality for reduced charge <= gap.
    result=[]
    for t in range((L+127)//128,(N+127)//128+1):
        d=base+gap+1-b*t
        if d<=0:break
        disc=d*d-4*a*x-1
        if disc<0:continue
        root=isqrt(disc)
        l=max(L,(t-1)*G+1,(d-root+2*a-1)//(2*a))
        h=min(N,t*G,(d+root)//(2*a))
        for m in range(l,h+1):
            result.append((A*m+B*t,x//m+a*m+b*t-base,m))
    return result


def _better(s, chosen, old_s, incumbent, coeffs):
    # Both objective numerators are floored per row. Differences of at
    # least the number of blocks determine the exact order without a
    # rational sum. Close comparisons are resolved by integer products.
    n=len(chosen)
    diff=s-old_s
    if diff<=-n:return True
    if diff>=n:return False
    left=0
    denom=1
    for x,i,j in zip(coeffs,chosen,incumbent):
        if i!=j:
            left=left*(i*j)+denom*x*(j-i)
            denom*=i*j
    return left<0 or (left==0 and chosen>incumbent)


def _run(c, N, H, D, k, report):
    N,H,D,k=map(index,(N,H,D,k))
    x,den=_weights(c)
    n=len(x)
    if not (n>0 and N>0 and H>0 and D in (96,128,256) and 0<=k<=n):
        raise ValueError("invalid N, H, D or k")
    L=(N+15)//16
    A=D//2+4*((D+127)//128)
    B=4*D
    unit=gcd(A,B); A//=unit; B//=unit
    def cost(m):return A*m+B*((m+127)//128)
    def inv(v):
        t,u=divmod(v,A*G+B)
        return t*G+max(0,(u-B)//A)
    budget=k*cost(L)+(n-k)*cost(N)
    ix=sorted((i for i in range(n) if x[i]>0),key=lambda i:-x[i])
    total=budget-(n-len(ix))*cost(L)
    def finish(sol, **extra):
        out=[L]*n
        for i,m in zip(ix,sol):out[i]=m
        used=sum(cost(m) for m in out)
        assert all(L<=m<=N for m in out) and used<=budget
        if report:
            value=sum((Fraction(z,den*m) for z,m in zip(x,out)),Fraction(0))
            return dict(rows=out,lower=value,upper=value,budget=budget*H*unit,
                        used=used*H*unit,**extra)
        return out
    if k==n or L==N:return finish([L]*len(ix),path='minimum')
    if len(ix)<=n-k:return finish([N]*len(ix),path='full_positive')
    weight=[x[i] << 48 for i in ix]
    m=len(ix)
    if weight[0]==weight[-1]:
        # At a fixed count of groups, identical coefficients admit group
        # capacities differing by at most one. Fill available rows evenly.
        q0=max(m*((L+127)//128),total//(A*G+B))
        q1=min(m*((N+127)//128),(total+m*A*(G-1))//(A*G+B))
        answer=None
        for q in range(q0,q1+1):
            t,r=divmod(q,m)
            cap=min(t*G,N)
            rows=min((total-B*q)//A,(m-r)*cap+r*min(N,(t+1)*G))
            if rows<m*L:continue
            if rows<=m*cap:
                j,u=divmod(rows,m)
                v=[j+1]*u+[j]*(m-u)
            else:
                j,u=divmod(rows-(m-r)*cap,r)
                v=[j+1]*u+[j]*(r-u)+[cap]*(m-r)
            f=sum(weight[0]//j for j in v)
            if answer is None or _better(f,v,best_score,answer,weight):
                answer,best_score=v,f
        return finish(answer,path='balanced_groups')
    # At most n-k positive blocks can be full. The next one is at its
    # lower limit at this price, as are all blocks with smaller weight.
    hi=weight[n-k]//(A*L*L)+1
    lo=0; upper=[N]*m; lower=[L]*m
    for _ in range(40):
        if hi-lo<=1:break
        lam=(lo+hi)//2
        a=lam*A; b=lam*B
        z=[_argmin(y,a,b,L,N) for y in weight]
        price=sum(cost(j) for j in z)
        if price>total:
            lo=lam;upper=z
        else:
            hi=lam;lower=z
            if price==total:break

    # Two one-coordinate feasibility repairs and the original binary
    # budget give primal upper bounds. A poor starting bound only slows
    # the exact DP, and cannot affect correctness.
    primals=[[N]*(n-k)+[L]*(m-(n-k))]
    # Simultaneous ties (e.g. a nearly uniform profile) can jump across
    # many groups at one price. Interleave both endpoint minimizers.
    seeds=[lower,upper]
    v=lower.copy()
    for i in range(m):
        if upper[i]!=lower[i]:
            v[i]=upper[i]
            seeds.append(v.copy())
    for z in seeds:
        delta=total-sum(cost(j) for j in z)
        if delta>=0:primals.append(z)
        for i,j in enumerate(z):
            if cost(j)+delta>=cost(L):
                v=z.copy()
                v[i]=min(N,inv(cost(j)+delta))
                primals.append(v)
    result=primals[0]
    score=sum(y//j for y,j in zip(weight,result))
    for z in primals[1:]:
        f=sum(y//j for y,j in zip(weight,z))
        if _better(f,z,score,result,weight):score,result=f,z
    # Any true optimum has summed integer floors strictly below score+m.
    lam=hi
    a=lam*A; b=lam*B
    base=[y//j+lam*cost(j) for y,j in zip(weight,lower)]
    lower_score=sum(base)-lam*total
    gap=score+m-1-lower_score
    assert gap>=0
    lists=[_options(y,a,b,A,B,L,N,base[i],gap) for i,y in enumerate(weight)]
    assert all(lists)
    # Rearrangement: a lexicographically maximal optimum for descending
    # weights has nonincreasing row counts. Its every prefix minimizes the
    # same-cost prefix problem (ties lexicographically maximal); otherwise a
    # better prefix could be substituted in the original unconstrained
    # problem. This permits both order pruning and one state per cost.
    order=list(range(m))
    dims=[len(lists[j]) for j in order]
    weights=[weight[j] for j in order]
    best=tuple(result[i] for i in order)
    rem_min=sum(v[0][0] for v in lists)
    rem_max=sum(v[-1][0] for v in lists)
    states={0:(0,())}
    peak=1
    for pos,i in enumerate(order):
        opts=lists[i]
        rem_min-=opts[0][0];rem_max-=opts[-1][0]
        cap=total-rem_min
        last=pos+1==m
        # For sorted choices all remaining counts are at most the current
        # count. Compute a cheap lower bracket for the feasible alternatives.
        end_prices=[]
        for cost_i,res_i,value in opts:
            future=cost_i+min(rem_max,(m-pos-1)*cost_i)
            end_prices.append(future)
        nxt={}
        for paid,(partial,history) in states.items():
            allowance=gap-partial
            cap_i=min(cap-paid,cost(history[-1]) if history else cap)
            start=bisect_left(end_prices,total-paid-allowance//lam)
            for j in range(start,len(opts)):
                cost_i,res_i,value=opts[j]
                if cost_i>cap_i:break
                paid2=paid+cost_i
                if res_i>allowance or (total-paid2-rem_max)*lam>allowance-res_i:continue
                r=partial+res_i
                if last:
                    f=r+lower_score+lam*(total-paid2)
                    cand=history+(value,)
                    if _better(f,cand,score,best,weights):
                        score,best=f,cand
                        gap=score+m-1-lower_score
                else:
                    prev=nxt.get(paid2)
                    if prev is not None and r>=prev[0]+pos+1:continue
                    cand=history+(value,)
                    if prev is None or _better(r,cand,prev[0],prev[1],weights):
                        nxt[paid2]=(r,cand)
        states=nxt
        peak=max(peak,len(nxt))
    answer=[L]*m
    for i,j in zip(order,best):answer[i]=j
    offsets=sum(min(0,z) for z in x)
    return finish(answer,path='exact_dp',peak=peak,counts=dims,
                  initial_dual=Fraction(lower_score,den<<48)+Fraction(offsets,den*L))


def solve(c,N,H,D,k):
    """Minimize sum(c_i/m_i), returning exact integer rows in input order."""
    return _run(c,N,H,D,k,False)


def solve_report(c,N,H,D,k):
    """As solve, plus exact Fraction bounds and single-layer-equivalent bytes."""
    return _run(c,N,H,D,k,True)

