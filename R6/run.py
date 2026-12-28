"""Frozen model-specific protocol. No task scores, answer keys or candidate search on this machine."""
from pathlib import Path
import json,sys,time,os,math
import torch,engine as e
from engine import Model,Read,iterate,DT,ORIG,write,info,kl,digest
def sets(r):
    L=r['n'];allids=set(range(L));arms={'full':[],'thin':sorted(allids)}
    for group,v in r['groups'].items():
        arms['drop_'+group]=list(v);arms['keep_'+group]=sorted(allids-set(v))
    for key in ['global','previous','equal_cost','last']:
        v=r['source_rows'][key]
        arms['sourceDrop_'+key]=v
        arms['sourceKeep_'+key]=sorted(allids-set(v))
    if r['shared']:
        for k,v in r['tail'].items():
            arms['tail_'+k]=v
            arms['alone_'+k]=sorted(allids-set(v))
    return arms
def canonical(arms):
    unique={};maps={}
    for k,row in arms.items():
        code=tuple(sorted(row));assert len(code)==len(set(code))
        maps[k]=unique.setdefault(code,k)
    return list(unique.values()),maps
def probe(p,hist,extra,repeat=False,comp=True,protect_marker=False):
    # Physical-source interventions are run once per distinct source only, at fixed token histories.
    tok=torch.cat([p.suffix,p.suffix.new_tensor([hist[:-1]])],1)
    arms={'full':[],**{'r'+str(i):[i] for i in range(p.model.L)}}
    for i in sorted(set(p.model.rule['owner'])):
        arms['s'+str(i)]=[n for n,h in enumerate(p.model.rule['owner'])if h==i]
    arms.update(extra);uniq,maps=canonical(arms);uniq=uniq[1:]
    size=12
    scores={};hold=None;maskgap=0.
    for b in range(0,len(uniq),size):
        names=uniq[b:b+size]
        plan=[[]]+[arms[n] for n in names]+[[]]*(1+size-len(names))
        def forward():return Read(p,plan,comp=comp,protect_marker=protect_marker).forward(tok,last=len(hist))[0]
        z=forward()
        assert torch.equal(z[0],z[-1]) and torch.isfinite(z).all()
        if hold is None:
            hold=z[0].clone()
            if repeat:assert torch.equal(z,forward())
        else:assert torch.equal(z[0],hold)
        loss=kl(z)
        for a,u in enumerate(['full']+names):
            scores[u]=loss[a].tolist()
        del z
    return {k:scores[v]for k,v in maps.items()},hold.argmax(-1).tolist()==hist
def synthesize(p,arms,repeat):
    labels,maps=canonical(arms);plan=[arms[k]for k in labels]+[[]]
    z,y=Read(p,plan).generate()
    assert torch.isfinite(z).all() and torch.equal(z[0],z[-1])and y[0]==y[-1]
    if repeat:
        z1,y1=Read(p,plan).generate()
        assert torch.equal(z,z1) and y==y1
    ans=dict(zip(labels,y));loss=dict(zip(labels,kl(z).tolist()))
    b=p.native_score
    same=bool(b.argmax()==z[0].argmax())
    err=float(kl(torch.stack([b,z[0]]))[1])
    return {k:ans[u]for k,u in maps.items()},{k:loss[u]for k,u in maps.items()},dict(top_same=same,kl_to_native=err)
def history(x,model):
    seq=x['ids'][:4]
    if x['eos'] and len(seq)<4:
        return seq+[model.ends[0]]
    return seq
def one(m,r,do_extra=False):
    i=r['ix'];test=i==0;check=i%12==0
    p=m.capture(r,check);p.check()
    native=m.native(m.prepare(r)[0])if check else None
    acts=sets(m.rule)
    out,first,ctrl=synthesize(p,acts,test)
    teacher=history(out['full'],m)
    # At most four teacher positions regardless of the exact identity of an end token.
    d,match=probe(p,teacher,acts,repeat=test)
    ctrl.update(check=check,repeat=test,teacher_stable=match,native=native,duplicate=True)
    res=dict(src=r['source'],set=r['tag'],index=i,qid=r['qid'],input=info(p),control=ctrl,answers=out,first=first,loss=d)
    if do_extra:
        aux={}
        for mode,seed,comp,protected in [('other',1,True,False),('none',0,False,False),('skip_first',0,True,True)]:
            p.reorder(seed)
            vals,same=probe(p,teacher,{},comp=comp,protect_marker=protected)
            assert same==match
            aux[mode]=vals
        res['extra']=aux
    return res
@torch.inference_mode()
def main():
    job,tag=sys.argv[1:3];d=Path(job);d.mkdir(exist_ok=False)
    clock=time.time();m=Model(tag);arms=sets(m.rule);uniq,mapping=canonical(arms)
    lock=json.loads(Path('predictions.json').read_bytes())
    for f,h in lock['input'].items():assert digest(f)==h
    phases=os.getenv('R6_SETS','doc:96,chart:96').split(',')
    write(d/'env.json',dict(**m.env,argv=sys.argv,script=digest(__file__),arms=arms,aliases=mapping,sets=phases,inputs=lock['input']))
    n=0;st=time.time()
    for stage in phases:
        kind,num=stage.split(':')
        for r in iterate(kind,0,int(num)):
            y=one(m,r,kind=='doc'and r['ix']<24)
            n+=1;write(d/f'i{n-1:04d}.json',y)
            print(n,kind,y['input']['n'],y['control']['top_same'],round(time.time()-st,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('completed',job,n,round(time.time()-clock,1),flush=True)
if __name__=='__main__':main()