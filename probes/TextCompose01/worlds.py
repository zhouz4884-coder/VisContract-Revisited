"""Index conventions for a finite diagnostic. Indices are zero-based."""
from itertools import permutations,product
import hashlib
perm=list(permutations(range(4)))
pairs=list(product(range(24),repeat=2))
def comp(x,y):
    return tuple(x[j]for j in y)
def turn(t):
    other=[j for j in range(4) if j!=t]
    return tuple(t if i==t else other[(other.index(i)+1)%3] for i in range(4))
def alter(pair):
    pi,vi=pair
    p,v=perm[pi],perm[vi]
    s=turn(p[0])
    return perm.index(comp(s,p)),perm.index(comp(v,s))
def groups():
    visited=set()
    for a in pairs:
        if a in visited:continue
        b=alter(a)
        c=alter(b)
        assert alter(c)==a and len({a,b,c})==3
        visited.update([a,b,c])
        i=min((a,b,c),key=lambda x:hashlib.sha256(('TCO1.1616.%02d.%02d'%x).encode()).hexdigest())
        yield i,alter(i),alter(alter(i))
    assert visited==set(pairs)
def forecast(pair,wrong):
    # Condition on a wrong valid in-set answer to the primary combined question.
    pi,vi=pair
    p,v=perm[pi],perm[vi]
    s=turn(p[0])
    t=v.index(wrong)
    assert t!=p[0]
    def predict(step):
        h=s if step==1 else comp(s,s)
        pred={'value':wrong,'row':v[h[t]],'entity':v[h[h[t]]],'right':v[p[0]]}
        assert len(set(pred.values()))==4
        return pred
    return predict(1),predict(2)
if __name__=='__main__':
    assert len(list(groups()))==192
    for x in pairs:
        p,v=map(perm.__getitem__,x)
        for y in set(v)-{v[p[0]]}:
            r=v.index(y)
            a=p.index(r)
            q=x
            for g in forecast(x,y):
                q=alter(q)
                u,w=map(perm.__getitem__,q)
                assert g==dict(value=y,row=w[r],entity=w[u[a]],right=w[u[0]])
    print('576 worlds, 192 triads, 3456 disjoint four-way predictions verified')
