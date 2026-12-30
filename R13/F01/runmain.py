"""No grading, no labels. Single unpadded example per inference, immutable per-page receipts."""
from pre13c import *
import hookmain as hook
import json,collections
def distributions(F,A,B):
    lf,la,lb=[x.double().log_softmax(-1) for x in (F,A,B)]
    pa,pf=la.exp(),lf.exp()
    gain=(pf*(lb-la)).sum(-1)
    direction=((pf-pa)*(B.double()-A.double())).sum(-1)
    cost=(pa*(la-lb)).sum(-1)
    error=(direction-cost-gain).abs()
    assert (error<=1.e-9*(1+gain.abs())).all()
    return torch.stack([gain,direction,cost,error],1).tolist()
def fork(a,b):
    res=[]
    for t in range(2):
        u=a['sequence'][t];v=b['sequence'][t]
        z=next((i for i,(q,w) in enumerate(zip(u['ids'],v['ids'])) if q!=w),min(u['length'],v['length']))
        res.append(dict(equal=u['ids']==v['ids'],pos=z,same_input=a['hist'][t]==b['hist'][t],
            marginA=u['top'][z][2] if z<u['length'] else None,marginB=v['top'][z][2]if z<v['length'] else None))
    return res
def k64(F,Z):
    f=F.double().log_softmax(-1);return (f.exp()*(f-Z.double().log_softmax(-1))).sum(-1)
def one(d,arm,F,fit=None,method='scatter'):
    begin=r.clock()
    rec,z=hook.gen(d,arm,method=method,fit=fit)
    histcheck(d,rec)
    assert z.shape==F.shape and torch.isfinite(z).all()
    assert rec['sha'][:2]==[older.hash_tensor(y)for y in z]
    rec.update(kl=r.kld(F,z).tolist(),kl64=k64(F,z).tolist(),tag=d.m.tag)
    if arm in ('LLL','HHH','21'):
        ref=original(d,arm)
        eq=compare(ref,rec)
        assert all(eq.values()),(d.m.tag,arm,d.j,eq,'full endpoint')
        err=max(abs(a-b) for a,b in zip(ref['kl'],rec['kl']))
        assert err<=1.e-8,err
        rec.update(identical=eq,kl_diff=err)
    rec.update(sec=r.clock()-begin)
    return rec,z
def teacher(d,locked):
    y=[older.raw_single(d.p,d.p.full,seq,False)[0] for seq in d.histories]
    assert [older.hash_tensor(z)for z in y]==locked['sha']
    return torch.stack(y)
def paircomp(arms,rec,data,F):
    traces={}
    for a,b in arms:
        if a not in rec or b not in rec:continue
        traces[a+'__'+b]=dict(fork=fork(rec[a],rec[b]),terms=distributions(F,data[a],data[b]))
    return traces
def generate(m,j,lock,output,alt=False,tech=None,subarms=None):
    t=r.clock()
    torch.cuda.reset_peak_memory_stats()
    info=lock['models'][m.tag]
    d=open_page(m,j,False)
    fp=Z/info['features'][str(j)]['file']
    assert sha(fp)==info['features'][str(j)]['sha']
    fixed_row=read(fp)
    assert fixed_row['receipt']==d.receipt and fixed_row['j']==j
    F=teacher(d,fixed_row)
    rec={};packets={};dups={};ties={};fits={}
    if tech in ('T','R','S','P','Q'):
        cal=read(Z/info['calibration']['file'])
        if tech in ('P','Q'):
            cal=read(Z/'tempfit'/m.tag/'summary.json')
            params=cal['temperature_fit']
        for a in ('12','21'):
            if tech in ('T','R','S'):fits['D'+a]={k:v[tech]for k,v in cal['fit'][a].items()}
            else:fits['D'+a]={k:dict(bias=v['bias'],temperature=v['beta']) for k,v in params[a].items()}
    arms=list(subarms or info['arms'])
    if tech in ('T','R','S','P','Q'):
        # No donor tensors reachable from the current hook's data object.
        import copy
        from types import SimpleNamespace
        owner_centers={}
        ref=G.devmeta(m.tag,j)
        for name in ('12','21'):
            info0=r.old_record(m,j,ref,'rot',name)
            original_pack=r.Pack(r.readfile(r.old_path(m.tag,j,'rot',info0),info0),info0,d.p,'rot')
            centers=[]
            for row in original_pack.cols:
                _,buf,h,dim,_=row[1];s=d.p.s
                center=torch.frombuffer(bytearray(buf[2*s*h*dim:2*(s+1)*h*dim]),dtype=torch.bfloat16).view(h,dim).cuda()
                centers.append(center)
            assert all(torch.equal(u,v) for u,v in zip(centers,d.mu))
            owner_centers[name]=centers
    for a in arms:
        inp=d
        if a.startswith('D'):
            name=a[1:];widget=copy.copy(d.p);widget.full=widget.blocks=d.packs[name]
            inp=SimpleNamespace(p=widget,m=d.m,pl=d.pl,mu=owner_centers[name],packs={name:d.packs[name]},j=j,histories=d.histories)
        rec[a],packets[a]=one(inp,a,F,fit=fits.get(a),method='gather' if alt else 'scatter')
        if not alt and a in ('LLH','HHL','LLI','HHI'):
            for char,flag in [('both','tie_cast'),('L','tie_L'),('H','tie_H')]:
                if char!='both' and a in ('LLH','HHL'):continue
                ck=rec[a]['checks']
                if ck.get(flag,0) or ck['teacher_only'].get(flag,0):
                    rep,z=one(inp,a,F,method='reverse' if char=='both' else 'reverse'+char)
                    ties[a+'.'+char]=dict(eq=compare(rep,rec[a]),sec=rep['sec'],abs_logits=(z-packets[a]).abs().max().item(),rec=rep)
        if j in (0,24,1,25) and a in ('LLH','HHL','LLI','HHI') and not alt:
            rep,z=one(d,a,F,method='gather')
            eq=compare(rep,rec[a])
            dups[a]=dict(eq=eq,sec=rep['sec'],abs_logits=(z-packets[a]).abs().max().item(),kl=rep['kl'],checks=rep['checks'])
            if not all(eq.values()):dups[a]['rec']=rep
        if j in (0,24):print('unit',m.tag,j,a,round(rec[a]['sec'],3),flush=True)
    pairs=[('LLL','LLH'),('HHL','HHH'),('LHL','LHH'),('HLL','HLH'),('LLL','HLL'),('HLL','HHL'),('HLH','HHH'),('LLI','LLH'),('HHI','HHH'),('LLH','HHH'),('LLH','21'),('LLL','21'),('HHH','21'),('HHL','21'),('R','Xr'),('Pr','HHH'),('D12','D21')]
    for a in arms:
        for other in ('LLL','HHH','21'):
            if a!=other:pairs.append((other,a))
    pair_rec=dict(rec)
    if tech:
        # Same fixed teacher, verify old logits through hashes for all direct follow-up contrasts.
        oldref=read(Z/'main.receipt.json')['rows'][m.tag][str(j)]
        assert sha(Z/oldref['file'])==oldref['sha']
        prior=read(Z/oldref['file'])['arms']
        names=['HHL','HLH','R','HHH'] if tech=='length' else ['LLL','21']
        for oldarm in names:
            z=torch.stack([hook.simple(d,oldarm,t)[0] for t in (1,2)])
            assert [older.hash_tensor(v)for v in z]==prior[oldarm]['sha'][:2],(oldarm,j,'followup fixed logits')
            pair_rec[oldarm]=prior[oldarm];packets[oldarm]=z
        for a in names:
            for b in arms:pairs.append((a,b))
    elif not alt:
        pairs.extend([('HHL','LLH'),('LLH','HHL'),('R','S'),('HHL','R'),('HHL','S'),('HLL','S'),('HLL','R')])
        for n in arms:
            if n.startswith(('LR','HR')):pairs.append((n,'LLH' if n.startswith('L') else 'HHH'))
    comp=paircomp(dict.fromkeys(pairs),pair_rec,packets,F)
    secs=r.clock()-t
    blob=dict(model=m.tag,j=j,archive=d.receipt,features=sha(fp),arms=rec,dups=dups,ties=ties,pairs=comp,
              elapsed=secs,peak=torch.cuda.max_memory_allocated(),utc=G.utc())
    path=output/f'i{j:02d}.json'
    checksum=write(path,blob)
    write(output/f'i{j:02d}.ok',dict(sha=checksum,n=len(arms),ids=G.key(arms),sec=secs))
    print('page',m.tag,j,len(arms),round(secs,2),blob['peak']>>20,flush=True)

def jobs(tag,label,op,lo='0',hi='48'):
    start=r.clock();lock=read(Z/'predictions.lock.json')
    assert lock['protocol']==sha(Z/'protocol.lock.json')
    for name,hsh in read(Z/'protocol.lock.json')['code'].items():assert sha(Z/name)==hsh,name
    m,meta=env(tag)
    target=Z/label/tag
    if not (target/'env.json').exists():write(target/'env.json',meta)
    else:write(target/('resume_'+lo+'_'+str(os.getpid())+'.json'),meta)
    tech=None;subarms=None
    if op=='followup':
        lk=read(Z/'followup.lock.json')
        tech=lk['technique'];subarms=lk['arms']
        assert tag in lk['tags']
    elif op=='check':
        subarms=['LLH','HHL','LLI','HHI']
    else:assert op=='main'
    try:
        for j in range(int(lo),int(hi)):
            if (target/f'i{j:02d}.ok').exists():
                assert sha(target/f'i{j:02d}.json')==read(target/f'i{j:02d}.ok')['sha']
                continue
            generate(m,j,lock,target,op=='check',tech,subarms)
        write(target/'finished.json',dict(sec=r.clock()-start,when=G.utc(),lo=lo,hi=hi))
        print('COMPLETE',tag,op,round(r.clock()-start,1))
    except BaseException as e:
        write(target/('failed'+str(os.getpid())+'.json'),dict(error=type(e).__name__,elapsed=time.monotonic()-start,when=G.utc()))
        raise
if __name__=='__main__':
    with torch.no_grad():jobs(*sys.argv[1:])
