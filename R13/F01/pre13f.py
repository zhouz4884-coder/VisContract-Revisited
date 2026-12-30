"""Frozen-teacher and ungraded endpoint rehearsal, plus generation to separate unscored records."""
from base13b import *
import fixed13final as fixed,geo13final as geo,hook13f as hook
import traceback
def histcheck(h,rec):
    assert rec['hist'][0]==G.key(h.histories[0])
    assert rec['hist'][1]==G.key(h.p.seq(1,rec['first']['text']))
    for turn,a in enumerate(['first','own']):
        y=rec[a];g=rec['sequence'][turn]
        assert h.m.answer(g['ids'])==y and g['length']==len(g['ids'])==len(y['ids'])+int(y['eos'])
        assert y['eos'] or g['length']==24
def compare(hist,new):
    return {k:hist[k]==new[k] for k in ('first','own','hist','length','sequence','sha')}
def original(d,a):
    name=hook.carrier(a)
    return d.old['cells'][d.cell]['records'][d.cell+'.A.GLOBAL.-.-.'+name+'.FIT.11.-.native']['record']
def smoke(d,views,which):
    off={}
    for a in which:
        begin=r.clock()
        y,w=hook.simple(d,a,verify=True)
        print('probe',d.m.tag,d.j,a,w['fp64'],w['fp32norm'],w['fp32_reduce'],flush=True)
        if a in ('LLL','HHH','21'):
            z=older.raw_single(d.p,d.packs[hook.carrier(a)],d.histories[0],False)[0]
            assert torch.equal(z,y),(a,d.j,'native CAL',float((y-z).abs().max()))
        w['sec']=r.clock()-begin;off[a]=w
    return off
def endpoint(d,verify=True,extra=False):
    rows={}
    for a in ['LLL','HHH','21']:
        rec,z=hook.gen(d,a,verify=False)
        histcheck(d,rec)
        o=original(d,a);eq=compare(o,rec)
        assert all(eq.values()),(d.m.tag,d.j,a,eq,'endpoint replay')
        rows[a]=dict(eq=eq,sign=G.key(rec['sha']),counts=rec['checks'])
    if verify:
        for a in (['LLH','HHL','HLH','LLI','S','R'] if extra else ['LLH','HHL']):
            y,w=hook.simple(d,a,verify=True)
            rows[a]=dict(check=w)
    return rows

def pre_model(m,dest):
    tag=m.tag;caldir=dest/'cal';pages=[]
    for j in range(12):
        t=r.clock();torch.cuda.reset_peak_memory_stats()
        d=open_page(m,j,True)
        details,first=fixed.page(d)
        pages.append(details)
        time1=r.clock()
        extra=smoke(d,first,(hook.ARM if j==0 else ['LLH','HHL','S','LLI'])) if j<4 else None
        out=dict(detail=details,receipt=d.receipt,sha=[older.hash_tensor(y) for y in first],moments=d.stats)
        secs=r.clock()-t
        out.update(time=secs,endpoint=extra,peak=torch.cuda.max_memory_allocated())
        write(caldir/f'p{j:02d}.json',out)
        print('CAL',tag,j,round(secs,2),'geometry',round(time1-t,2),out['peak']>>20,flush=True)
        del d,first
        if j==3:print('pilot complete',tag,flush=True)
    summary=geo.calibration(pages)
    if summary['Q']['decision']=='refine':
        pg=[]
        for j in range(12):
            d=open_page(m,j,True)
            o,_=fixed.page(d,steps=4096,check=False)
            pg.append(o);write(caldir/f'refine{j:02d}.json',o)
            print('refined',tag,j,flush=True)
        summary=geo.calibration(pg)
    print('SUMMARY',tag,summary['Q'],[summary['eta'][a]['values'] for a in 'LH'])
    write(caldir/'summary.json',summary)
    dev=memo_dev(m,dest,summary)
    return summary,dev
def memo_dev(m,dest,summary):
    dev=[]
    for j in [0,24,1,25]+list(range(2,24))+list(range(26,48)):
        t=r.clock();torch.cuda.reset_peak_memory_stats()
        d=open_page(m,j,False)
        details,first=fixed.page(d,summary['denom'],check=False)
        z=torch.stack(first)
        native,ff=older.single(d.p,d.p.full,baseline(d.p),'0',{},native=True)
        assert torch.equal(torch.stack(ff),z),('BF',m.tag,j)
        extra=endpoint(d,True,j==0) if j in (0,1,24,25) else None
        dev.append(details)
        secs=r.clock()-t
        out=dict(detail=details,receipt=d.receipt,sha=[older.hash_tensor(y) for y in first],j=j,tag=m.tag,
            time=secs,endpoint=extra,peak=torch.cuda.max_memory_allocated())
        write(dest/'features'/f'p{j:02d}.json',out)
        print('prediction',m.tag,j,round(secs,2),out['peak']>>20,flush=True)
        del d,z,native,ff
    ss=geo.summary(dev)
    write(dest/'features'/'summary.json',ss)
    return ss

def cross(m,dest):
    for j in [0,24]:
        t=r.clock();d=open_page(m,j,False)
        details=endpoint(d,True,False)
        write(dest/f'cross{j:02d}.json',dict(tag=m.tag,j=j,items=details,time=r.clock()-t))
        print('cross',m.tag,j,round(r.clock()-t,2))

@torch.no_grad()
def run(tag,label,op):
    t=r.clock()
    dest=Z/label/tag;assert not dest.exists()
    m,meta=env(tag)
    write(dest/'env.json',meta)
    try:
        if op=='cross':cross(m,dest)
        elif op=='pre':pre_model(m,dest)
        else:raise ValueError
        write(dest/'finished.json',dict(seconds=r.clock()-t,when=G.utc()))
        print('COMPLETE',tag,op,round(r.clock()-t,1))
    except BaseException as e:
        write(dest/'failed.json',dict(error=type(e).__name__,elapsed=time.monotonic()-t,when=G.utc()))
        raise
if __name__=='__main__':run(*sys.argv[1:])
