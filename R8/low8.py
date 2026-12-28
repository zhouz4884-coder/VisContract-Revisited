"""Frozen reserve cohort. Round-trip real bit streams in memory, no reading questions at encoding time."""
import sys,json,hashlib,time,torch,numpy as np
from pathlib import Path
import engine4 as e,visual as v,low_archive as arc,batch8 as batch,low_plan as lp,fisher8,quant,dialog_io as dc
from engine4 import Model,digest,write,Read
from tight_plan import solve
def schedules(meta,n,plan,ref):
    p=meta['price'];h=meta['heads'];w=min(p)
    # 2-bit payload plus all BF16 center and per-row FP16 gain fields.
    fee=n*sum(p)//8+sum(p)+4*n*h*len(p)
    bound=fee//w;m=(n+15)//16
    nums=solve(ref['policy']['measures']['joint'],[x//w for x in p],m,n,bound)
    gd=meta['sources']['global'];width=[x//w for x in p]
    gp=np.isin(np.arange(len(p)),gd)
    order=solve(np.asarray(width)*gp*np.bincount(meta['owner']),width,m,n,bound)
    assert np.dot(p,nums)<=fee and np.dot(p,order)<=fee
    return dict(cal=nums,global_weight=order),fee
def emit(m,x,sha,ref,plans):
    p,emb,blank=v.capture(m,x,sha,'doc')
    order=v.plan.maxmin(v.plan.unitgram(emb.cpu().numpy()))
    rowmap,cap=schedules(m.rule,p.n,plans,ref);all_lengths={**rowmap,'full':[p.n]*len(m.rule['price'])}
    layouts={k:[[n,16,16]for n in rows]for k,rows in all_lengths.items()}
    for k,a in plans.items():layouts[k]=[[p.n,i,j]for i,j in a]
    memo={};buffers={};stat={}
    for k,layout in layouts.items():
        blob,fee=arc.encode(p,order,layout,memo)
        stat[k]=dict(sha=hashlib.sha256(blob).hexdigest(),bytes=len(blob),charge=fee)
        if k in plans:assert fee==cap
        buffers[k]=blob
    assert len({stat[k]['bytes']for k in plans})==1
    return p,blank,buffers,stat,order,rowmap
@torch.inference_mode()
def evaluate(m,im,sha,qs,source,plans,check):
    p,blank,buffers,stats,order,rowmap=emit(m,im,sha,source,plans)
    q1,q2=[q['q']for q in qs]
    f,end=dc.native(m,im,q1)
    assert end==p.end and torch.equal(blank['input_ids'][:,:end],f['input_ids'][:,:end])
    first=f['input_ids'][0,end:].tolist();sep=dc.bridge(m,first,q1)
    if check:dc.check(m,im,first,q1,q2)
    n,s=p.n,end-p.n
    del p,blank
    labels=list(buffers)
    pkts=[arc.parse(m,buffers[k])for k in labels]
    labels.append('repeat');pkts.append(pkts[labels.index('fisher')])
    ctl=arc.replay(m,pkts)
    z,b=ctl.answer_rows([first]*len(labels))
    own=[dc.suffix(m,sep,q1,y['text'],q2)for y in b]
    z2,c=ctl.answer_rows(own)
    assert torch.equal(z[labels.index('fisher')],z[-1])and torch.equal(z2[labels.index('fisher')],z2[-1])
    y=dict(zip(labels,[dict(first=u,own=w,suffix=len(a))for u,w,a in zip(b,c,own)]))
    for j,k in enumerate(labels):
        for i,k2 in enumerate(labels[:j]):
            if k in plans and k2 in plans and plans[k]==plans[k2]:
                assert y[k]==y[k2]and buffers[k]==buffers[k2]
    ff=labels.index('full');K=e.kl(z[[ff]+list(range(len(labels)))])[1:]
    native=None;solo={}
    if check:
        a=m.native(f);b0,_=dc.native(m,im,q1,a['text'],q2);native=[a,m.native(b0)]
        for k in ['full','fisher','separate','u22','joint_rate']:
            obj=arc.replay(m,[pkts[labels.index(k)]])
            a=obj.answer_rows([first])[1][0]
            u=obj.answer_rows([dc.suffix(m,sep,q1,a['text'],q2)])[1][0]
            solo[k]=[a,u]
    return dict(src=sha,qids=[q['id']for q in qs],N=n,s=s,rows=rowmap,order=order,storage=stats,answers=y,
           native=native,solo=solo,firstkl=dict(zip(labels,K.tolist())),duplicate=True)
def run(job,tag):
    d=Path(job);d.mkdir(exist_ok=False)
    m=Model(tag);ref=json.loads(v.origin(tag).read_bytes())
    fit=fisher8.calibrate(m)
    write(d/'env.json',dict(**m.env,argv=sys.argv,script=digest(__file__),fit=fit,
         deps={f:digest(f)for f in ('low_archive.py','visual.py','position_plan.py','quant.py','bits.py','fisher8.py','low_plan.py','engine4.py','dialog_io.py','batch8.py','tight_plan.py','reserve96.json','reserve96.zip','二位预算预案.md')}))
    t0=time.time()
    for j,sha,im,qs in dc.cases('reserve96'):
        assert all(u['src']!=sha for u in fit['cal'])
        rec=evaluate(m,im,sha,qs,ref,fit['layouts'],not j%12)
        write(d/f'i{j:04d}.json',dict(**rec,index=j))
        print(j+1,round(time.time()-t0,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert j==95;print('completed',96)
if __name__=='__main__':run(*sys.argv[1:])