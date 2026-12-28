"""Locality-pattern intervention on fresh parents, and a strict-budget Gemma-only use case."""
import os,sys,math,json,time,hashlib,torch,numpy as np
from pathlib import Path
import family6,scan,adapters3 as ad,physical3 as pp,row_trial as rt,row_controls as rc,row_solver,rules,tasks_long
from adapters3 import t,b,a,DT,sha,write
def inspect(net):
    config=net.config.text_config
    full=[5,11,17,23,29]
    types=getattr(config,'layer_types',None)
    assert net.L>=31
    if net.name_r5=='gemma':
        assert [k for k,name in enumerate(types)if name=='full_attention']==full and config.sliding_window==1024
    else:assert not types or len(set(types))==1
    return dict(center=full,left=[i-1 for i in full],right=[i+1 for i in full],first=list(range(5)),last=list(range(net.L-5,net.L)))
def masks(net,phases):
    high=(1<<net.L)-1
    plan=[('bf',0),('full',0),('thin',high)]
    for a,S in phases.items():
        code=rules.code(S)
        plan.extend([('drop_'+a,code),('keep_'+a,high^code)])
    plan.append(('repeat',0));return plan
def critical(net,proc,r,plan,check):
    net.group,net.G=1,net.L
    u=scan.pre(net,proc,r,1,check)
    assert all(x.bit_count()==5 or x.bit_count()==net.L-5 for k,x in plan if k.startswith(('drop_','keep_')))
    length=u['cache'][0][0].size(2)+u['ts'].size(1)+24
    if net.name_r5=='gemma':assert length<1024
    out,meta,_=tasks_long.generate(net,proc,u,plan,False)
    if check:assert (out,meta,None)==tasks_long.generate(net,proc,u,plan,False)
    return dict(output=out,metrics=meta,N=u['n'],m=u['m'],limit=length,first=u['ctl']['native_replay_same'])
def app(net,proc,r,phases,rule,coef,check):
    net.group,net.G=2,17
    cache,s,e,pos,tpl,cut=pp.prefix(net,proc,r['image'])
    H,_,D=cache[0][0].shape[1:];N=e-s
    plan=rc.pick(rule,coef,coef,N,H,D,row_solver.solve)
    rank=rt.ranking(cache,s,e,plan)
    limit=2*plan['cap']
    a0,b0=plan['low'],N
    while a0<b0:
        m=(a0+b0+1)//2
        if 5*rc.cost(N,H,D)+29*rc.cost(m,H,D)<=limit:a0=m
        else:b0=m-1
    width=a0
    assign={**{k:[N if i in q else width for i in range(net.L)] for k,q in phases.items()},
           'flat':[plan['flat']]*34,'sqrt':np.repeat(plan['rows']['sqrt'],2).tolist()}
    assert all(sum(rc.cost(m,H,D)for m in a)<=limit for a in assign.values())
    arms=['bf']+[f'{k}_{q}'for q in ('top','random')for k in assign]+['duplicate']
    pack=[]
    for i,(k,v) in enumerate(cache):
        order=np.random.default_rng(int(hashlib.sha256((r['src']+'layer'+str(i)).encode()).hexdigest()[:16],16)).permutation(N)
        rows={'bf':np.arange(N)}
        for key,lengths in assign.items():
            m=lengths[i]
            rows[key+'_top']=np.sort(rank[:m])
            rows[key+'_random']=np.sort(order[:m])
        rows['duplicate']=rows['sqrt_random']
        idx=torch.tensor(np.stack([np.pad(rows[z],(0,N-len(rows[z])),mode='edge')for z in arms]),device='cuda')
        widths=[len(rows[z])for z in arms]
        mat=rt.pack_layer(k,v,idx,s,e,check,widths)
        pack.append((*mat,idx,torch.tensor(widths,device='cuda')))
    f,s1,e1,cut1=pp.prep(net,proc,r['image'],r['q'],'doc')
    assert (s,e,cut)==(s1,e1,cut1) and torch.equal(f['input_ids'][:,:cut],tpl['input_ids'][:,:cut])
    tokens=f['input_ids'][:,cut:].cuda()
    # row_trial expects this label for the paired identity check.
    labels=['sqrt' if name=='sqrt_random' else name for name in arms]
    y=rt.generate(net,proc,(cache,s,e,pos),pack,labels,tokens)
    if check:assert y==rt.generate(net,proc,(cache,s,e,pos),pack,labels,tokens)
    y['sqrt_random']=y.pop('sqrt')
    return dict(output=y,width=width,limit=limit,rows=assign,group_bytes={q:sum(rc.cost(m,H,D)for m in a)for q,a in assign.items()})
@torch.inference_mode()
def main():
    job,model,cal=sys.argv[1:4]
    if 'PHASE_MEM' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['PHASE_MEM']),0)
    d=Path(job);d.mkdir(exist_ok=False);net,proc=ad.load(model);phases=inspect(net);plan=masks(net,phases)
    cfg=Path(cal)/'choice.json';rule=json.loads(cfg.read_bytes())
    coef=rc.coefficient([json.loads(x.read_bytes())for x in sorted(Path(cal).glob('i*.json'))])
    ad.sets['phase']=('doc_phase96.zip','doc_phase96.json','doc')
    write(d/'env.json',dict(**ad.identity(net),script=sha(__file__),choice=sha(cfg),argv=sys.argv,phases=phases,plan=plan,
           layer_types=getattr(net.config.text_config,'layer_types',None),row=sha(rt.__file__),scanner=sha(scan.__file__),
           archive=sha('doc_phase96.zip'),questions=sha('doc_phase96.json')))
    start=time.time()
    for i,r in enumerate(ad.iterate('phase',0,96)):
        tol=critical(net,proc,r,plan,i==0)
        target=app(net,proc,r,phases,rule,coef,i==0)if model=='gemma' else None
        write(d/f'i{i:04d}.json',dict(qid=r['qid'],src=r['src'],index=i,critical=tol,application=target))
        print(i+1,round(time.time()-start,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert i==95
    print('completed',i+1)
if __name__=='__main__':main()