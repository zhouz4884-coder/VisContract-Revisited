"""Frozen selection rules, for equal counts of identical decoder blocks only."""
import numpy as np
def code(seq):return sum(1<<int(z) for z in set(seq))
def block_ids(v,n):return [i for i in range(n) if (1<<i)&int(v)]
def allocation(rule):
    n=rule['n'];a=np.array(rule['a']);b=np.array(rule['b'])
    k=int(round(n*3/7));p=rule['pairs']['proposed']
    tau=(k-1)/(n-2)
    def best(w,disable=False):
        order=list(map(int,np.argsort(w,kind='stable')))
        keep=order[:k]
        if disable and set(p)<=set(keep):
            keep.remove(max(p,key=order.index));keep.append(order[k])
        return sorted(keep)
    first=best(a);screened=best(a,True);weighted=best((1-tau)*a+tau*b)
    # Fixed background selected by depth, excluding proposed blocks. No evaluation labels.
    rest=[i for i in range(n) if i not in p];B=rest[:k-2];u,v=rest[k-2:k]
    return dict(n=n,k=k,tau=tau,primary=p,policies=dict(
        prefix=list(range(k)),direct=first,guard=screened,weighted=weighted,restore=best(b),
        hazard=sorted(B+p),exchange=sorted(B+[u,v]),shift1=sorted(B+[p[0],u]),shift2=sorted(B+[p[1],v])))
def plan(rule):
    a=allocation(rule)
    i,j=rule['pairs']['proposed'];u,v=rule['pairs']['tail']
    codes=[('bf',0),('full',0),('K2',0),('V2',0),('weakA',1<<i),('weakB',1<<j),('weakAB',(1<<i)|(1<<j)),
            ('lastAB',(1<<u)|(1<<v)),('lastA',1<<u),('lastB',1<<v)]
    codes.extend((k,code(z)) for k,z in a['policies'].items())
    codes.append(('repeat',0))
    assert all(len(x)==a['k'] and len(set(x))==len(x) for x in a['policies'].values())
    return codes
