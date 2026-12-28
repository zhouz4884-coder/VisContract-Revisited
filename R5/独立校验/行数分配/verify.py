"""Self-contained correctness controls, no external data, model, or network."""
from pathlib import Path
import ast, math, itertools, json, random, sys, time, platform
from fractions import Fraction as F
from hashlib import sha256
from allocate import solve,solve_report,_argmin,_options
from math import ceil

ROOT=Path(__file__).resolve().parent
RNG=random.Random(20261228)
def original(m,h,d):
    return h*(m*d//2+4*(math.ceil(m/128)*d+m*math.ceil(d/128)))

def raw(c,N,h,d,k):
    L=ceil(N/16)
    target=k*original(L,h,d)+(len(c)-k)*original(N,h,d)
    r=solve_report(c,N,h,d,k)
    x=r['rows']
    assert len(x)==len(c) and all(type(v)==int and L<=v<=N for v in x)
    actual=sum(original(v,h,d) for v in x)
    assert r['used']==actual<=target==r['budget']
    score=sum((F(a)/b for a,b in zip(c,x)),F(0))
    assert score==r['upper']==r['lower']
    if 'initial_dual' in r:assert r['initial_dual']<=score
    assert solve(c,N,h,d,k)==x
    return x,score

def dp_gold(c,N,h,d,k):
    # Deliberately exhaustive resource DP. Independent of Lagrange logic.
    L=ceil(N/16);n=len(c)
    K=k*original(L,h,d)+(n-k)*original(N,h,d)
    den=math.lcm(*[F(q).denominator for q in c],1)
    common=math.lcm(*range(L,N+1))*den
    seq=[(i,original(i,h,d)) for i in range(L,N+1)]
    states={0:0}
    for j,w in enumerate(c):
        nxt={}
        tab=[(q,int(common*F(w)/i)) for i,q in seq]
        lim=K-(n-j-1)*original(L,h,d)
        for b,z in states.items():
            for p,val in tab:
                t=b+p
                if t>lim:break
                if t not in nxt or val+z<nxt[t]:nxt[t]=val+z
        # exact Pareto deletion
        states={};best=None
        for q in sorted(nxt):
            if best is None or nxt[q]<best:
                best=nxt[q];states[q]=best
    return F(min(states.values()),common)

def check():
    # Evaluate only the literal nbytes definition from the local reference file.
    # No imports or other project code are run.
    src=ROOT.parents[1]/'store_format.py'
    node=next(v for v in ast.parse(src.read_text(encoding='utf8')).body if isinstance(v,ast.FunctionDef) and v.name=='nbytes')
    context={'math':math}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec'),context)
    for h,d in itertools.product((1,4,8,32),(96,128,256)):
        for i in range(1,16001):assert original(i,h,d)==context['nbytes'](i,h,d)
    checked=0
    for rep in range(2000):
        N=RNG.randint(3,1200);L=RNG.randint(1,N)
        A,B=RNG.choice([(13,96),(17,128)])
        price=RNG.randint(1,10**8)
        x=RNG.randint(0,4*price*A*N*N)
        a,b=price*A,price*B
        f=lambda m: x//m+a*m+b*((m+127)//128)
        vals=[f(m) for m in range(L,N+1)]
        best=min(vals)
        v=_argmin(x,a,b,L,N)
        assert L<=v<=N and f(v)==best
        gap=RNG.randint(0,max(vals)-best+1)
        got=_options(x,a,b,A,B,L,N,best,gap)
        assert got==[(A*i+B*((i+127)//128),z-best,i) for i,z in enumerate(vals,L) if z<=best+gap]
    for rep in range(180):
        n=RNG.randint(1,5);N=RNG.randint(2,10);k=RNG.randrange(n+1)
        c=RNG.choices([-1.,0,1.,1.0000000000000002,F(1,3),.001,109],k=n)
        d=RNG.choice([96,128,256]);L=ceil(N/16)
        got=raw(c,N,4,d,k)[1]
        cost=k*original(L,4,d)+(n-k)*original(N,4,d)
        best=min(sum(F(x)/m for x,m in zip(c,v)) for v in itertools.product(range(L,N+1),repeat=n)
                 if sum(original(m,4,d) for m in v)<=cost)
        assert got==best,(got,best,c,N,k)
    # Exact DP across grouping boundaries, including real-size n=6 and n=17.
    cases=[]
    for rep in range(60):
        n=RNG.randint(2,8);N=RNG.choice([127,128,129,135,154,241,255,256,257,261,287,331,385])
        c=RNG.choices([0,1,1.00000000001,.02,4.1,3,F(1,7)],k=n)
        cases.append((c,N,RNG.choice([96,128,256]),RNG.randint(1,n-1)))
    for n,N,k in [(6,256,3),(6,257,3),(6,301,2),(6,385,3),(17,256,16),(17,257,16)]:
        cases.extend([([1]*n,N,96,k),([1+i%3 for i in range(n)],N,256,k)])
    for c,N,d,k in cases:
        got=raw(c,N,2,d,k)[1]
        gold=dp_gold(c,N,2,d,k)
        assert got==gold,(c,N,d,k,got,gold)
    # Oracle for large N: exactly two positive weights, allowance for one full block.
    for N in [256,257,3008,3073,15999,16000]:
        for d in (96,128,256):
            for a,b in [(1,1),(1,1.0000000000000002),(5,7),(1,1.e-200)]:
                x,val=raw([0,0,0,0,a,b],N,8,d,5)
                L=ceil(N/16)
                cash=original(L,8,d)+original(N,8,d)
                j=N;best=None
                for i in range(L,N+1):
                    while original(i,8,d)+original(j,8,d)>cash:j-=1
                    t=F(a)/i+F(b)/j
                    if best is None or t<best:best=t
                assert val==best
                checked+=1
    for bad in ([float('inf')],[float('nan')],[]):
        try:solve(bad,3008,4,128,1)
        except ValueError:pass
        else:raise AssertionError(bad)
    return dict(reference_nbytes_inputs=12*16000,scalar_pruning_checks=2000,
                small_enumerations=180,exact_resource_dp=len(cases),large_two_positive_oracle=checked,
                source_sha256=sha256(src.read_bytes()).hexdigest(),
                algorithm_sha256=sha256((ROOT/'allocate.py').read_bytes()).hexdigest(),
                version=sys.version.split()[0],platform=platform.system())
if __name__=='__main__':
    result=check()
    print(result)
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')

