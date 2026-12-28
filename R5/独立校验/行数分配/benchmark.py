"""Synthetic single-process CPU timings; no dependency outside this directory."""
from allocate import solve
import hashlib,json,statistics,math,time,random,sys,platform
from pathlib import Path
D=Path(__file__).parent
def fee(j,h,d):
    return h*(j*d//2+4*(((j+127)//128)*d+j*((d+127)//128)))

def run():
    rng=random.Random(20261228)
    times=[];slow=[]
    for n,N in [(7,3008),(6,256),(9,1280),(17,257),(17,3008),(17,16000)]:
        vals=[]
        for rep in range(3):
            options={'equal':[1]*n,'nearly_equal':[1+1.e-8*rng.random() for _ in range(n)],
                     'repeated':[1+i%3 for i in range(n)],
                     'uniform':[rng.random() for _ in range(n)],
                     'log':[10**rng.uniform(-2,2) for _ in range(n)],
                     'skew':[1e6]+[rng.random() for _ in range(n-1)]}
            k=round(3*n/7)
            for d in [96,128,256]:
                h=(1,4,8)[rep]
                for kind,c in options.items():
                    start=time.perf_counter_ns()
                    m=solve(c,N,h,d,k)
                    elapsed=(time.perf_counter_ns()-start)/1e6
                    assert sum(fee(j,h,d) for j in m)<=k*fee((N+15)//16,h,d)+(n-k)*fee(N,h,d)
                    vals.append(elapsed)
                    slow.append(dict(n=n,N=N,h=h,d=d,k=k,kind=kind,repeat=rep,ms=elapsed))
        row=dict(n=n,N=N,k=k,calls=len(vals),median_ms=statistics.median(vals),
                 p95_ms=sorted(vals)[math.ceil(len(vals)*.95)-1],max_ms=max(vals))
        times.append(row);print(row,flush=True)
    result=dict(seed=20261228,rows=times,measurements=slow,
                python=sys.version.split()[0],platform=platform.system(),
                algorithm_sha256=hashlib.sha256((D/'allocate.py').read_bytes()).hexdigest())
    (D/'timings.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':run()

