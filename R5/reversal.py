"""Frozen two-budget falsification on common teacher histories."""
import os,sys,json,hashlib,random,itertools,time
from pathlib import Path
import numpy as np
def choose(rule):
    n=rule['n'];ks=round(n*.25),round(n*.70)
    a=np.asarray(rule['a']);b=np.asarray(rule['b'])
    w=[a+(b-a)*((k-1)/(n-2)) for k in ks]
    c=[]
    for i,j in itertools.combinations(range(n),2):
        x,y=[float(p[i]-p[j]) for p in w]
        c.append((x*y<0,min(abs(x),abs(y)),-i,-j,x,y))
    flip,dist,u,v,x,y=max(c)
    return dict(n=n,pair=[-u,-v],ks=list(ks),prediction=[x,y],flip=flip,count=sum(int(z[0]) for z in c))
def plan(lock,src):
    n=lock['n'];i,j=lock['pair']
    others=[u for u in range(n) if u not in (i,j)]
    assert len(others)==n-2
    random.Random('budget_20261228_'+src).shuffle(others)
    rows=[];masks=[]
    for k in lock['ks']:
        windows=[]
        for r in range(n-2):
            u=(others+others)[r:r+k-1]
            z=sum(1<<h for h in u)
            pair=[z|1<<i,z|1<<j]
            assert all(x.bit_count()==k for x in pair)
            windows.append(pair);masks.extend(pair)
        assert len({t for p in windows for t in p})==2*(n-2)
        for h in others:assert sum((1<<h)&u!=0 for u,v in windows)==k-1
        rows.append(windows)
    return rows,masks
def main():
    import torch,family6,scan
    import adapters3 as ad
    from adapters3 import sha,write
    job,model,cal=sys.argv[1:4];d=Path(job);d.mkdir(exist_ok=False)
    choice=Path(cal)/'choice.json';lock=choose(json.loads(choice.read_bytes()));print('lock',lock)
    net,proc=ad.load(model)
    chunk=8 if model in ('llava','3','intern','25') else 16
    sets=os.getenv('R5_REV','doc:27,text:24,chart:32').split(',')
    assert net.G==lock['n']
    write(d/'env.json',dict(**ad.identity(net),lock=lock,chunk=chunk,sets=sets,choice=sha(choice),argv=sys.argv,script=sha(__file__),probe=sha(scan.__file__)))
    st=time.time();ix=0
    @torch.inference_mode()
    def one(r):
        u=scan.pre(net,proc,r,4,r['idx']==0,'B16')
        windows,ids=plan(lock,r['src']);vals={};base=None;steps=len(u['ctl']['teacher'])
        for offset in range(0,len(ids),chunk):
            cur=ids[offset:offset+chunk]
            maps=[('bf',0),('full',0)]+[(str(k),k) for k in cur]+[('pad',0)]*(chunk-len(cur))+[('dup',0)]
            def compute():
                return ad.forward(net,u['pos'],u['inputs'],scan.Ctrl(net,u,maps),len(maps),steps)
            z=compute()
            if r['idx']==0 and offset==0:assert torch.equal(z,compute())
            if base is None:base=z[:2].clone()
            assert torch.equal(base,z[:2]) and torch.equal(z[1],z[-1])
            lp=z.float().log_softmax(-1)
            kl=(lp[0].exp()*(lp[0]-lp)).sum(-1)
            assert torch.isfinite(kl).all()
            for val,k in zip(kl[2:].tolist(),cur):vals[k]=val
        inputs=dict(qid=r['qid'],src=r['src'],ordinal=r['idx'],N=u['n'],teacher=u['ctl'],matched=base[0].argmax(-1).tolist()==u['ctl']['teacher'])
        return dict(**inputs,cost=vals,duplicate=True,windows=windows)
    for s in sets:
        tag,num=s.split(':')
        for r in ad.iterate(tag,0,int(num)):
            val=one(r);val['set']=tag
            write(d/f'i{ix:04d}.json',val);ix+=1
            print(ix,tag,round(time.time()-st,1),flush=True)
    print('completed',ix)
if __name__=='__main__':main()