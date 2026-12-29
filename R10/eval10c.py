"""Offline file write/reopen, then fixed-shape deployed replay. Locked before calling."""
from risk10c import *
def targetnames(final):
    return {e['name']+'_'+e['rule']:(e['layout'],e['rule'],[]) for e in final['deploy']}
def tokey(a):
    return a['sha']+'_'+a['rule']
def qbase(p):
    if p.model.tag=='Q':
        import qq10
        u=qq10.from_archive(p.model,p.s,p.N,p.delta,p.src)
        return u
    return SimpleNamespace(model=p.model,start=p.start,s=p.s,N=p.N,full=(None,)*len(p.model.rule["price"]))
def decode_page(p,manifest,folder,cache):
    q={};m=p.model
    for name,entry in manifest.items():
        packet,logical=read_pk(m,entry,folder,cache)
        location(p,packet,logical);q[name]=packet[1]
    return q
def probe(p,name,packets,records,codec,shifts):
    """Simple replay for one diagnostic pair; stable fixed shape on both turns."""
    ask,two=p.histories();m=p.model
    packs=[(packets[k],records[k]['layout'],records[k]['rule']) for k in name]
    h=replay(m,qbase(p),packs,codec,shifts)
    z,y=h.answer_rows([ask]*len(packs))
    zz=ready(h,two)[:,0]
    more=[p.seq(1,r['text'])for r in y]
    _,u=h.answer_rows(more)
    return z,zz,y,u
def sweep(p,packets,records,codec,shifts,batch):
    """Reserve a fixed BF16 teacher and a duplicate BF16 slot. All batches share the same real maximum suffix."""
    F='BF16';m=p.model;hists=p.histories()
    R=[n for n in packets if n!=F];x,two=hists
    first={};more={};kl0={};kl1={};answers={};batchlog=[];chunks=[]
    runtime=qbase(p)
    for j in range(0,len(R),batch-3):
        names=[F]+R[j:j+batch-3]
        names+=[F]*(batch-len(names));chunks.append(names)
        t=clock();h=replay(m,runtime,[(packets[k],records[k]['layout'],records[k]['rule'])for k in names],codec,shifts)
        z,y=h.answer_rows([x]*batch);z2=ready(h,two)[:,0]
        assert torch.equal(z[0],z[-1])and torch.equal(z2[0],z2[-1])and y[0]==y[-1]
        for zt,store in [(z,kl0),(z2,kl1)]:
            d=loss(zt[:1],zt).tolist()
            for k,r in zip(names,d):
                if k in store:assert abs(store[k]-r)<1.e-10
                store[k]=r
        for k,v in zip(names,y):
            if k in first:assert first[k]==v
            else:first[k]=v;more[k]=p.seq(1,v['text'])
        batchlog.append(dict(keys=names,first_s=clock()-t,hashes=[H(blob(z[0])),H(blob(z2[0]))]))
        del h,z,z2
    widest=max(more,key=lambda k:len(more[k]))
    for names,rec in zip(chunks,batchlog):
        t=clock();h=replay(m,runtime,[(packets[k],records[k]['layout'],records[k]['rule'])for k in names],codec,shifts)
        seqs=[more[k]for k in names];seqs[-1]=more[widest]
        z,ys=h.answer_rows(seqs)
        assert ys[0]==ys[-2]and torch.equal(z[0],z[-2])
        for k,y in zip(names[:-1],ys[:-1]):
            val=outrec(first[k],y,x,more[k],kl0[k],kl1[k])
            if k in answers:assert answers[k]==val
            else:answers[k]=val
        rec.update(second_s=clock()-t,widths=[len(x),len(two),len(more[widest])])
        del h,z
    return answers,batchlog
def singles(p,pk,rec,codec,shifts,names):
    full='BF16';out={};tm=clock()
    for k in [full]+list(dict.fromkeys(names)):
        x,z,y,u=probe(p,[k],pk,rec,codec,shifts)
        if k==full:bf=x;bf2=z
        out[k]=outrec(y[0],u[0],p.seq(0),p.seq(1,y[0]['text']),loss(bf,x),loss(bf2,z))
    return out,clock()-tm
def useplans(folder,rate):
    bdir=Path(folder)/str(rate);f=dp.load(bdir)
    assert f['protocol']==digest('protocol.lock.json')
    return f
def gen(m,j,p,d,folder,rate,plan,batch,shifts):
    codec=plan['meta']['codec']
    full='BF16';v0=[[16,16]]*len(p.full)
    t=clock();sh=Shelf(p,codec)
    specs={full:(v0,full,[])}
    for entry in plan['deploy']:
        k=tokey(entry)
        specs[k]=(entry['layout'],entry['rule'],[])
    fp=d/'files'/str(j)/str(rate)
    records=pack_forward(m,sh,specs,fp)
    assert len(set(v['bytes']for k,v in records.items()if k!=full))==1
    ti=clock();columns=sh.columns;del sh
    return t,ti,records,fp,columns
def scorejob(m,p,rate,plan,prepared,batch,shifts,j):
    t,tw,rec,fp,columns=prepared;codec=plan['meta']['codec'];t=clock()
    full='BF16'
    if codec=='rtn':
        cost=20
        for key in rec:rec[key]['calibration_table_bytes']=cost if key!=full else 0
    pk=decode_page(p,rec,fp,{})
    assert all(torch.equal(a,b) for x,y in zip(pk[full],p.full)for a,b in zip(x,y))
    tr=clock()
    ys,logs=sweep(p,pk,rec,codec,shifts,batch)
    after=clock()
    # Single non-padded diagnostic covering principal decision (and smoke grid on start of each split).
    modes=plan['meta']['rules'];g1,g2=modes
    keys=[]
    for pair in ['CF_'+g1,'CF_'+g2]:
        if pair in plan['layouts']:
            keys.append(dp.h(plan['layouts'][pair])+'_'+g2)
    if j in (0,24):
        keys.extend(tokey(v)for v in plan['deploy']if v['name']in ('J','F','CF_'+g1,'CF_'+g2) and v['rule']in modes)
    solo,dt=singles(p,pk,rec,codec,shifts,keys)
    out=dict(files=rec,answers=ys,solo=solo,batches=logs,solo_s=dt,read_s=tr-t,deploy_s=after-tr,write_s=tw-prepared[0],columns=columns)
    if codec=='rtn':
        names=[k for k in pk if rec[k]['rule']=='RTN']
        mixed=[];rt={}
        for lo in range(0,len(names),batch-3):
            keys=[full]+names[lo:lo+batch-3]
            keys+=[full]*(batch-len(keys))
            a,b,xx,yy=probe(p,keys,pk,rec,'rot',None)
            # Extra unshifted native vs same-shape zero table, aligned max suffix within this control
            u,v,x,z=probe(p,keys,pk,rec,'rtn',shifts)
            assert torch.equal(a[0],a[-1])and torch.equal(u[0],u[-1])
            for i,k in enumerate(keys):
                rt[k]=dict(first=xx[i],own=yy[i],kl=[float(loss(a[0],a[i])),float(loss(b[0],b[i]))],
                    zero=[x[i],z[i]],gap1=float((a[i]-u[i]).abs().max()),gap2=float((b[i]-v[i]).abs().max()))
        out['unshifted']=rt
    return out
def rtn_diagnostics(p,shifts):
    sh=Shelf(p,'rtn');S=len(p.full);res=[]
    for turn,x in enumerate(p.histories()):
        _,wat=watch(p,x)
        tmp={str(i):[[i,1]]*S for i in range(1,6)}
        st,_=measure(p,sh,wat,tmp,1,turn,do_root=False)
        for itm in st:
            b=int(itm['bit'])
            itm['applied']=shifts[b-1];itm['shifted']=itm['delta']+shifts[b-1]
        by={}
        for i,cap in wat.items():
            s=sh.m.rule['owner'][i];a=group_fields(p,cap,s,1)
            for n in range(1,6):
                K=sh.col(s,0,n,'RTN')[0,:,p.s:].float();z=a.q@K.transpose(-2,-1)
                before=z.softmax(-1)@a.V;after=(z+shifts[n-1]).softmax(-1)@a.V
                by[i,n]=float((after-before).abs().max())
        for itm in st:itm['iso_m_max']=by[int(itm['reader']),int(itm['bit'])]
        res.extend(st)
    return res
@torch.no_grad()
def runeval(job,folder,tag,codec='rot',batch='17',lo='0',hi='48'):
    torch.backends.cuda.matmul.allow_tf32=False
    batch=int(batch);d=Path(job);d.mkdir();folder=Path(folder)
    rates=(1.5,2.)if codec=='rtn'else (1.25,1.5)
    plans={b:useplans(folder,b)for b in rates}
    assert all(plan['meta']['tag']==tag and plan['meta']['codec']==codec for plan in plans.values())
    shifts=None if codec=='rot'else rd(folder/'shift.lock.json')['applied_BF16']
    m=make_model(tag);torch.set_num_threads(1)
    if tag!='Q':
        import archive
        archive.strip(m)
    write(d/'env.json',dict(**stamp(m),nr=batch,codec=codec,pool={str(r):digest(folder/str(r)/'pool.lock.json')for r in rates},rules=shifts))
    for j in range(int(lo),int(hi)):
        torch.cuda.reset_peak_memory_stats();t=clock();p=get(m,j)
        packets={r:gen(m,j,p,d,folder,r,plans[r],batch,shifts)for r in rates}
        p=bind(p)
        out={str(r):scorejob(m,p,r,plans[r],packets[r],batch,shifts,j)for r in rates}
        meta=rtn_diagnostics(p,shifts)if codec=='rtn'else []
        sec=clock()-t;peak=torch.cuda.max_memory_allocated()
        write(d/f'i{j:04d}.json',dict(j=j,idx=p.idx,src=p.src,N=p.N,s=p.s,qids=[q['id']for q in p.qs],hist=list(map(key,p.histories())),
             groups=out,diagnostic=meta,seconds=sec,peak=peak))
        print(j,p.idx,[len(v['files'])for v in out.values()],round(sec,2),peak>>20,flush=True)
        del p,out,packets
    print('completed',job)
if __name__=='__main__':runeval(*sys.argv[1:])