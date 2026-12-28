"""Frozen same-budget policies. Select rows using only stored image state, source hashes and fixed calibration."""
from pathlib import Path
import json,math,hashlib,random
import numpy as np
from rules import allocation
METHODS=['bf','high','prefix','direct','weighted','single','att_binary','flat','shared','uniform','linear','mass','sqrt','uniform_ring','sqrt_ring','duplicate']
def cost(m,h,d):
    return h*(m*d//2+4*(math.ceil(m/128)*d+m*math.ceil(d/128)))
def capacity(N,H,D,n,k):
    m=math.ceil(N/16)
    maximum=k*cost(m,H,D)+(n-k)*cost(N,H,D)
    lo=m;hi=N
    while lo<hi:
        a=(lo+hi+1)//2
        if n*cost(a,H,D)<=maximum:lo=a
        else:hi=a-1
    return maximum,lo
def coefficient(items):
    n=sum(u.startswith('single')for u in items[0]['scores'])
    scores=np.array([[np.mean(rec['scores']['single'+str(i)]['high'])for i in range(n)] for rec in items])
    step=np.array([e['n']/e['m']-1 for e in items])
    assert np.all(step>0) and np.min(scores)>=0
    return (scores/step[:,None]).mean(0)
def pick(rule,c,mass,N,H,D,solver):
    w=allocation(rule)
    n=w['n'];k=w['k'];low=math.ceil(N/16)
    cap,flat=capacity(N,H,D,n,k)
    c=np.asarray(c,dtype=float);mass=np.asarray(mass,dtype=float)
    assert len(c)==len(mass)==n and np.min(c)>=0 and np.min(mass)>=0
    def work(weights):
        return list(map(int,solver(list(map(float,weights)),N,H,D,k)))
    sq=work(c);linear=work(c*c);mass_rows=work(mass*mass)
    hi=[N]*n;avg=[flat]*n
    def binary(seq):return [low if u in seq else N for u in range(n)]
    settings={name:binary(w['policies'][name])for name in ['prefix','direct','weighted']}
    settings.update(bf=hi,high=hi,single=binary(np.argsort(c,kind='stable')[:k]),att_binary=binary(np.argsort(mass,kind='stable')[:k]),
                    flat=avg,uniform=avg,shared=sq,linear=linear,mass=mass_rows,sqrt=sq,uniform_ring=avg,sqrt_ring=sq,duplicate=sq)
    sizes={name:sum(cost(m,H,D)for m in row) for name,row in settings.items()}
    assert set(settings)==set(METHODS)
    assert all(low<=x<=N for row in settings.values()for x in row)
    assert all(B<=cap for key,B in sizes.items()if key not in ('bf','high'))
    assert sizes['prefix']==sizes['direct']==sizes['weighted']==cap
    return dict(rows=settings,cost=sizes,cap=cap,low=low,flat=flat,H=H,D=D,N=N,k=k,n=n)
def support(assignment,source,g,rank):
    N=assignment['N'];allrows=assignment['rows'];L=g*assignment['n']
    assert len(rank)==N and np.array_equal(np.sort(rank),np.arange(N))
    ring=np.random.default_rng(int(source[:16],16)).permutation(N)
    cursor={'sqrt_ring':0,'uniform_ring':0}
    original=np.arange(N,dtype=np.int64)
    for layer in range(L):
        order=np.random.default_rng(int(hashlib.sha256((source+'layer'+str(layer)).encode()).hexdigest()[:16],16)).permutation(N)
        selected={}
        for name in METHODS:
            m=allrows[name][layer//g]
            if name in cursor:
                ids=ring[(np.arange(m)+cursor[name])%N]
                cursor[name]=(cursor[name]+m)%N
            elif name in ('sqrt','uniform','linear','mass','duplicate'):ids=order[:m]
            else:ids=rank[:m]
            selected[name]=np.sort(ids) if m<N else original
        assert np.array_equal(selected['sqrt'],selected['duplicate'])
        yield selected
def unit():
    N=921;n=7;k=3;g=4
    from choose import choose
    for N in (60,129,921,3000):
        lock=choose(json.loads(Path('results/CalQ.json').read_bytes())['items'])
        s=pick(lock,np.arange(1,n+1),np.arange(2,n+2),N,4,128,lambda c,N,H,D,k:[capacity(N,H,D,len(c),k)[1]]*len(c))
        rows=list(support(s,'bc'*32,g,np.arange(N)))
        for key in ('uniform_ring','sqrt_ring'):
            hist=np.bincount(np.concatenate([p[key]for p in rows]),minlength=N)
            assert np.ptp(hist)<=1
        print(N,s['low'],s['flat'],s['cap'])
if __name__=='__main__':unit()