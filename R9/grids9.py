"""All cells in fixed (00,10,01,11) order. Different tables may reuse columns."""
from core9 import TABLES,units,identity,BASE
from copy import deepcopy
import itertools
def declared():
    d=deepcopy(TABLES)
    for i in (2,4,7,8,10,11):
        u=deepcopy(TABLES['N'])
        for at in (1,3):
            u[at]=deepcopy(u[at-1]);u[at][13]=[1,1]
            u[at][i]=[2,1] if i==4 else [2,2]
        d['E'+str(i)]=u
    return d
GRIDS=declared()
def validate():
    price=[1+int(i in (4,9,14))for i in range(15)]
    seen={identity(z)for q in GRIDS.values()for z in q[:3]}
    used={identity(q[-1])for q in GRIDS.values()}
    assert not (seen & used)
    for k,arr in GRIDS.items():
        c=[units(price,r) for r in arr]
        assert c==([54]*4 if k in ('X','C')else [50,50,54,54] if k=='D'else[54,54,58,58]),(k,c)
        assert arr[0][14]==arr[1][14]and arr[2][14]==arr[3][14]
    return len(seen),len(used)
if __name__=='__main__':print(validate())