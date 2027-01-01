"""Exploratory replication after natural.py. Frozen layer 16 and correction strength 1.
New named entities, digit set and evidence pairs. Same prompt skeleton. Never tune on this sweep.
"""
import natural as N
from setup_model import *
import random
random_source=random.Random(614413)
perm=list(permutations(range(4)))
pairs=list(zip(random_source.sample(perm,24),random_source.sample(perm,24)))
order=random_source.sample(perm,24)
digits.copy_(torch.tensor([ids(str(i))[0]for i in range(6,10)]))
qs=[ask('What is the code of the box belonging to '+letter+'?') for letter in 'WXYZ']
q=rows(qs)
assert q.shape==question.shape
def experiment(layout,out):
    results=[]
    for j in range(3):
        cs=pairs[8*j:8*j+8]
        examples=[];code=None
        for l,(p,v) in enumerate(cs):
            a=order[8*j+l] if layout=='together' else range(4)
            b={'sorted':range(4),'together':a,'opposite':range(3,-1,-1),'independent':order[8*j+l]}[layout]
            ptext=''.join(f'Box {i+1} belongs to {"WXYZ"[p.index(i)]}.\n'for i in a)
            vtext=''.join(f'Box {i+1} has code {6+v[i]}.\n'for i in b)
            prefix=intro+ptext+vtext
            row=ids(prefix)
            assert len(row)==92 and all(ids(prefix+qq)==row+ids(qq) for qq in qs)
            new=torch.where((torch.tensor(row)[:,None]==digits).any(-1))[0]
            if code is None:code=new
            assert code.numel()==4 and torch.equal(new,code)
            assert torch.equal(torch.tensor(row)[new],digits[[v[i]for i in b]])
            examples.append(row)
        x=torch.tensor(examples)
        cache=fan(run(x,native=True))
        qbatch=q.repeat(8,1)
        before=run(qbatch[:,:-1],cache,native=True)
        base=run(qbatch[:,-1:],before,score=True,native=True)
        whole=run(qbatch,cache,score=True,native=True)
        diff=float((base-whole).abs().max())
        assert diff<.003 and torch.equal(base.argmax(1),whole.argmax(1))
        records={}
        for mode in ('base','center','amplify','mean_only','roll1','roll2','roll3'):
            z,r=N.check(qbatch[:,-1:],before,code,16,mode,mode in ('base','center'))
            if mode=='base':assert torch.equal(z,base)
            records[mode]=r
        results.append(dict(runs=records,y=[[v[i] for i in p]for p,v in cs],gap=diff))
        print(layout,j,round(time.monotonic()-stamp,1),flush=True)
    put(Path(out)/('replica_'+layout+'.json'),results)
if __name__=='__main__':
    stamp=time.monotonic()
    for k in ('sorted','opposite','together','independent'):experiment(k,sys.argv[1])
