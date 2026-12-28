"""Validate a frozen, location-blind prediction with fixed interventions on other pages."""
import json,sys,time,torch,math,hashlib,itertools,random,os
from pathlib import Path
import adapters as ad,scan as s
from adapters import t,b,a,write,sha
def msk(seq):return sum(1<<int(i) for i in seq)
def plan_for(rule,img):
    G=rule['n'];allmask=(1<<G)-1;assert G>=6
    groups={}
    for key,seq in rule['pairs'].items():groups.setdefault(tuple(seq),[]).append(key)
    ids=[0,allmask];pairs=[]
    # same-budget verification, random background chosen from the other blocks using page hash only
    for (i,j),tags in groups.items():
        u,v=1<<i,1<<j
        ks=[k for k in range(G) if k not in [i,j]]
        random.Random('r5-20261228'+img+str((i,j))).shuffle(ks)
        c,d=ks[:2];bg=msk(ks[2:2+round(G*3/7)-2])
        swaps=[bg|msk(x) for x in [(i,j),(c,d),(i,c),(j,d),(i,d),(j,c)]]
        assert len(set(x.bit_count() for x in swaps))==1
        cards=[0,u,v,u|v];low=[allmask^x for x in cards[::-1]]
        ids.extend(cards+low+swaps)
        pairs.append(dict(pair=[i,j],tags=tags,hi=cards,lo=low,swaps=swaps))
    return list(dict.fromkeys(ids)),pairs
def details(pairs,table,teacher):
    baseline=teacher.float();lt=baseline.log_softmax(-1);T=lt.exp()
    v=baseline.topk(2).indices
    def metrics(y):
        lp=y.log_softmax(-1)
        return (T*(lt-lp)).sum(-1).clamp_min(0)
    scores={k:metrics(z) for k,z in table.items()}
    def contrast(items):
        y0,a,b,w=[table[u] for u in items]
        z=a+b-y0
        l0,la,lb,lw=[scores[u] for u in items];ls=metrics(z)
        measure=lw-la-lb+l0;fc=lw-ls;cc=ls-la-lb+l0
        logp=z.log_softmax(-1)
        pure=(logp.exp()*(logp-w.log_softmax(-1))).sum(-1)
        direction=((logp.exp()-T)*(w-z)).sum(-1)
        assert (pure+direction-fc).abs().max()<.001
        curv=(a.log_softmax(-1)+b.log_softmax(-1)-y0.log_softmax(-1)).logsumexp(-1)
        assert (cc-curv).abs().max()<.001
        def margin(g):
            x=g.gather(1,v)
            return x[:,0]-x[:,1]
        return {k:x.tolist() for k,x in dict(E=measure,F=fc,C=cc,pure=pure,direction=direction,
            margin=-margin(w)+margin(a)+margin(b)-margin(y0),sumsolo=la+lb-2*l0,joint=lw-l0,
            first=la-l0,second=lb-l0).items()}
    out=[]
    for e in pairs:
        s1,s2,w1,w2,q1,q2=[scores[k] for k in e['swaps']]
        cmp=s1+s2-.5*(w1+w2+q1+q2)
        out.append(dict(pair=e['pair'],tags=e['tags'],hi=contrast(e['hi']),lo=contrast(e['lo']),matched=cmp.tolist(),swaps=e['swaps']))
    return out,scores
def run(net,proc,r,rule,anchor='B16',check=False):
    u=s.pre(net,proc,r,4,check,anchor)
    ids,pairs=plan_for(rule,r['src']);table={};n=len(u['ctl']['teacher'])
    # Constant batch shape per model; cache slots are projected natively before the direct reading intervention.
    chunk=7 if net.name_r5 in ('llava','3') else 12
    base=None
    for ix in range(0,len(ids),chunk):
        here=ids[ix:ix+chunk]
        codes=[('bf',0),('full',0),('low',(1<<net.G)-1)]+[(str(k),k) for k in here]+[('pad',0)]*(chunk-len(here))
        ctl=s.Ctrl(net,u,codes)
        z=ad.forward(net,u['pos'],u['inputs'],ctl,len(codes),n)
        if base is None:base=z[:3].clone()
        assert torch.equal(z[:3],base)
        for j,k in enumerate(here):table[k]=z[j+3].clone()
    assert torch.equal(table[0],base[1]) and torch.equal(table[(1<<net.G)-1],base[2])
    results,scores=details(pairs,table,base[0]);ss=list(scores.keys())
    return dict(qid=r['qid'],image=r['src'],scores={str(k):scores[k].tolist() for k in ss},checks=results,ctl=u['ctl'],
        n=u['n'],m=u['m'],teacher_match=base[0].argmax(-1).tolist()==u['ctl']['teacher'],ncodes=len(ids),duplicate=True)
@torch.inference_mode()
def main():
    job,name,folder,anchor=sys.argv[1:5];d=Path(job);d.mkdir(exist_ok=False)
    cfg=Path(folder)/'choice.json';rule=json.loads(cfg.read_bytes())
    start=time.time();net,proc=ad.load(name);assert net.G==rule['n']
    write(d/'env.json',dict(**ad.identity(net),argv=sys.argv,scanner=sha(s.__file__),script=sha(__file__),rules=rule,lock=sha(cfg)))
    print('loaded',name,round(time.time()-start,2),flush=True);j=0
    for tag,stop in [('doc',27),('text',24)]:
        for r in ad.iterate(tag,0,stop):
            out=run(net,proc,r,rule,anchor,j==0);out['set']=tag
            write(d/f'i{j:04d}.json',out);j+=1
            print(j,round(time.time()-start,2),out['n'],out['ctl']['native_replay_same'],out['ncodes'],int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',j,flush=True)
if __name__=='__main__':main()
