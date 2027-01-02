from forward17 import *
from collections import Counter
e=Model(model)
x=json.loads(Path('input/cal_facts.jsonl').read_text().splitlines()[0])
for style in job['styles']:
 try:
    z=derive(x,style)
    o=render(model,z,[read_order(z,a)for a in range(6)])
    p=render(model,z,[write_order(z,a)for a in range(6)],'w')
    assert o.n==p.n and o.q==p.q and torch.equal(o.pre[:,o.v0:],p.pre[:,p.v0:])
    print('tokens',style,o.pre.shape,o.v0,len(o.q[0]),o.slots,flush=True)
    if job['run']:
        n=e.encode(o)
        base,st=e.ask(n,return_z=True)
        s=e.encode(p)
        e.o=o
        c,norm=transplant(n,s,o.slots[z['focus']])
        answers,z0=e.ask(c,return_z=True)
        own,_=transplant(n,n,o.pos)
        sham,z1=e.ask(own,return_z=True)
        assert torch.equal(st,z1)and base==sham and gap(n,own)==0
        print('success',style,torch.cuda.max_memory_allocated(),norm.mean().item(),sum(sum(t['stopped'])for t in base),flush=True)
        del n,s,c,st,own,z0,z1
 except Exception:traceback.print_exc()
