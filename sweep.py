"""Layer experiments. Controls share the same current-layer dequantization and batch.
No physical claim from these masks; next serialization enforces useful layouts."""
import thinstore as t
import sys
old=t.Paths
def recipe(n,B,N,l):
    z=lambda m: (m,{'none':0,'static':B,'all':N,'new':B}[m])
    if n.startswith('skip'):return z('none' if l<int(n[4:]) else 'all')
    if n.startswith('thin'):return z('static' if l<int(n[4:]) else 'all')
    if n.startswith('stop'):return z('none' if l>=int(n[4:]) else 'all')
    if n.startswith('end'):return z('static' if l>=int(n[3:]) else 'all')
    if n in ('ref','direct','pre7','pre14','zero14','pre11','zero7'):
        if n.startswith('pre') and l<int(n[3:]):return z('static')
        if n.startswith('zero') and l<int(n[4:]):return z('none')
        if n!='ref' and l>14:return z('new')
        return z('all')
    if n.startswith('band'):
        a,b=map(int,n[4:].split('-'));return z('all' if a<=l<b else 'static')
    if n=='midnone':return z('all' if 10<=l<23 else 'none')
    if n.startswith('late'):
        j=int(n[4:]);return z('new' if l>14 else 'static' if l<j else 'all')
    raise ValueError(n)
class Mixed(old):
    def __init__(self,page,arms):
        self.names=arms
        B=page.B;N=page.n
        plans=[]
        for n in arms:
            if 'new' in [recipe(n,B,N,l)[0] for l in range(28)]:plans.append((14,'all','new',B))
            else:plans.append((27,'all','all',N))
        super().__init__(page,plans)
        self.groups={l:[recipe(n,B,N,l) for n in arms] for l in range(28)}
        self.account=[sum(self.groups[l][j][1] for l in range(28)) for j in range(len(arms))]
def evaluate(net,tk,page,inp,arms,cap):
    ctl=Mixed(page,arms)
    a,f=t.forward(net,tk,page,inp,arms,ctl,cap)
    return a,{n:ctl.account[i] for i,n in enumerate(arms)}
if __name__=='__main__':
    t.batch=evaluate
    t.trial()
