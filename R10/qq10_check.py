"""Single-card calibration benchmark and explicit DEV1 old-eight controls; no score or reference labels."""
from pathlib import Path
import argparse,gc,json,math,sys,time
import torch
import qq10 as q
import qq10_regress as reg

def output(folder):
    from base10 import P
    root=q.regular(P)
    path=Path(folder)
    if path.is_absolute()or not path.parts or '..' in path.parts:raise ValueError('new relative output directory required')
    d=root
    for k in path.parts:
        if (d/k).is_symlink():raise ValueError('symlink')
        d=d/k
        if d.exists():q.regular(d)
    if d.exists():raise FileExistsError(d)
    d.mkdir(parents=True)
    return q.regular(d)
def begin():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter(),torch.cuda.memory_allocated()
def finish(start):
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start[0],initial=int(start[1]),increment=int(torch.cuda.max_memory_allocated()-start[1]),
                peak=int(torch.cuda.max_memory_allocated()),reserved=int(torch.cuda.max_memory_reserved()))
def kl(a,b):
    x=a.double().log_softmax(-1);y=b.double().log_softmax(-1)
    return float((x.exp()*(x-y)).sum(-1).mean())
def probe(p,x,T,b,ref):
    state=begin()
    # Expand only a single page reference. The layer-level stacks and SDPA shapes are real.
    out=q.Replay(p,[p.full]*b).forward(x,last=T)
    rec=finish(state)
    assert out.shape[:2]==(b,T) and torch.isfinite(out).all()
    rec.update(status='ok',batch=b,duplicate=bool(torch.equal(out[0],out[-1])),
               max_v_solo=float((out-ref).abs().amax()),max_v_first=float((out-out[:1]).abs().amax()),
               reference_kl=kl(ref,out[0]),first_sha=q.hash_tensor(out[0]),
               matching_top=int((out.argmax(-1)==ref.argmax(-1)[None,:]).sum()))
    assert rec['duplicate']
    return rec
@torch.no_grad()
def memory(m,folder,j):
    import base10 as b
    p=q.calpage(m,j)
    a=p.teacher()[0];tok=list(a['ids'])
    T=min(4,len(tok)+int(a['eos']));assert 1<=T<=4
    x=p.seq(0)+tok[:T-1]
    # If a short answer ends before T=4, this profile also includes preceding prefix logits.
    # No extra generated token or padded answer is used as a teacher target.
    assert len(x)>=4
    ref,heads=q.watch(p,x,4)
    assert len(heads)==28
    qshape=[list(v.shape)for v in heads[0]]
    del heads
    records=[]
    for width in (1,8,16,24,32):
        gc.collect();torch.cuda.empty_cache()
        try:rec=probe(p,x,4,width,ref)
        except torch.cuda.OutOfMemoryError:
            rec=dict(status='OOM',batch=width,peak=int(torch.cuda.max_memory_allocated()))
        records.append(rec)
        b.write(folder/f'b{width:02d}.json',rec)
        print('memory',width,rec,flush=True)
        if rec['status']=='OOM':
            gc.collect();torch.cuda.empty_cache();break
    data=dict(j=j,i=p.idx,src=p.src,qid=p.qs[0]['id'],N=p.N,s=p.s,start=p.start,delta=p.delta,
         actual_teacher_T=T,profile_T=4,input_length=len(x),watch_shapes=qshape,profiles=records)
    b.write(folder/'i0000.json',data)
    assert records[0]['status']=='ok'
@torch.no_grad()
def old_one(m,j,folder,old_folder,batch45):
    import base10 as b,codec10 as c
    t=begin()
    item=b.W['dev'][j];idx=item['i'];assert idx in reg.OLD
    page=q.base(m,j);sh=c.Shelf(page)
    # Both archive generation and code comparison precede any access to the prompts.
    td=folder/f'page{j:03d}'
    banks={};fees={}
    for name,bits in [('u22',2),('u33',3)]:
        layout=[[bits,bits]for _ in range(28)]
        pair,fees[name]=c.store_one(sh,td,layout,'LS')
        assert pair[0]==page.start
        banks[name]=pair[1]
    digest=reg.concat_hash(lambda i,side,bit:sh.raw[i,side,bit,'LS'])
    del sh
    saved=q.enrich(page)
    assert saved.src==item['src'] and saved.idx==idx
    result=reg.replay(saved,b.image(j),saved.qs,idx,old_folder,tables=banks,code_sha=digest,batch45=batch45)
    result.update(j=j,qids=item['qids'],envelope=fees,concat_sha=digest,resource=finish(t))
    return result
def main():
    import base10 as b
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['memory','old']);ap.add_argument('job')
    ap.add_argument('--qfixed',default='../R9/Qfixed')
    ap.add_argument('--lo',type=int,default=0);ap.add_argument('--hi',type=int,default=8)
    ap.add_argument('--cal',type=int,default=0)
    ap.add_argument('--no-batch45',action='store_true')
    a=ap.parse_args()
    assert 0<=a.cal<12 and 0<=a.lo<a.hi<=8
    assert len(b.W['dev'])==48 and len(b.W['cal'])==12
    assert b.W['overlap']==list(reg.OLD)
    if a.mode=='old':
        refs=reg.id_receipt(a.qfixed)
        for i,src in refs:
            assert len([r for r in b.W['dev']if r['i']==i and r['src']==src])==1
    folder=output(a.job);start=time.monotonic()
    m=q.load()
    env=b.stamp(m)
    env.update(mode=a.mode,driver=q.digest(__file__),regression=q.digest(reg.__file__),adapter=q.digest(q.__file__),
               limits=[a.lo,a.hi],batch45=not a.no_batch45)
    b.write(folder/'env.json',env)
    if a.mode=='memory':
        memory(m,folder,a.cal)
    else:
        for seq,k in enumerate(range(a.lo,a.hi)):
            j=next(row['j']for row in b.W['dev']if row['i']==reg.OLD[k])
            try:r=old_one(m,j,folder,a.qfixed,not a.no_batch45)
            except torch.cuda.OutOfMemoryError:
                b.write(folder/f'failure_{k:04d}.json',dict(status='OOM',j=j,peak=int(torch.cuda.max_memory_allocated())))
                raise
            b.write(folder/f'i{seq:04d}.json',r)
            print('old',j,r['index'],[(v['native_vs_old']['sequence'],v['branches']['full']['sequence'])
                  for v in r['checks']],r['resource'],flush=True)
    print('completed',a.mode,a.job,round(time.monotonic()-start,3),flush=True)
if __name__=='__main__':main()

