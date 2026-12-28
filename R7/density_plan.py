"""Change effective row supply of *other* global sources; preserve per-position coverage in the crossed pair."""
import numpy as np
def schedules(r,N):
    g=r['sources']['global'];p=r['price'];m=(N+15)//16
    assert len(set(p[i]for i in g))==1
    z={'full':[N]*len(p),'reference':[N if i in g else m for i in range(len(p))]}
    for a in (1,2,3):
        n=(a*N+3)//4
        base=[n if i in g else m for i in range(len(p))]
        x='q'+str(a)
        for i,target in enumerate(('last','prev')):
            k=base.copy();k[g[-1-i]]=N;z[x+target]=k
        floor,res=divmod((len(g)-1)*n+N,len(g))
        t=base.copy()
        for j,i in enumerate(g[::-1]):t[i]=floor+int(j<res)
        z[x+'equal']=t
        assert len(set(np.dot(p,z[x+u])for u in ('last','prev','equal')))==1
        assert sorted(z[x+'last'])==sorted(z[x+'prev'])
    z['duplicate']=z['q1last']
    return z