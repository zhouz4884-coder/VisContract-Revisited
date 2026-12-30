"""Primary or duplicated cross-card trajectories. One atomic, hashed result and its logical mappings per page."""
from routing12c import *
from design12 import ORDER,DEVICE
import sys,os,json,time,math
def scores(v):return torch.stack(list(v))
def logits(f,p,full):
    if full:return older.single(p,f.pack,f.bits,f.shift,fold,None,native=f.method=='native')
    assert f.method=='native'
    h=p.histories()
    z=[older.raw_single(p,f.pack,s,False)[0]for s in h]
    return dict(hist=[key(t)for t in h],length=list(map(len,h)),sha=[H(c.blob(t))for t in z]),z
def k64(a,b):
    x,y=a.double().log_softmax(-1),b.double().log_softmax(-1)
    return (x.exp()*(x-y)).sum(-1)
def diffs(v,p):
    if 'sequence'not in v:return {}
    out={}
    for i,(a,b)in enumerate(zip(p['sequence'],v['sequence'])):
        x,y=a['ids'],b['ids']
        if x==y:continue
        k=next((k for k,t in enumerate(zip(x,y))if t[0]!=t[1]),min(len(x),len(y)))
        out[str(i)]=dict(index=k,ref=a['top'][k][2]if k<len(x)else None,arm=b['top'][k][2]if k<len(y)else None,same=p['hist'][i]==v['hist'][i])
    return out
def identical(a,b,where):
    ok=all(a.get(k)==b.get(k)for k in ('hist','first','own','length','sha','sequence'))
    assert ok,(where,'endpoint mismatch',a.get('sha'),b.get('sha'))
    assert all(abs(q-z)<1.e-8 for q,z in zip(a['kl'],b['kl'])),where
def redo_text(m,v):
    for i in (0,1):
        assert m.answer(v['sequence'][i]['ids'])==v[['first','own'][i]],'retokenization'
    return True
def fb_check(r,F,temp,done,iso):
    # FP64 paired exact identity checked at EACH full-vocabulary position. Keep reported FP32-based KL separate.
    ref=temp['T'];P=F.double().softmax(-1);T=ref.double().softmax(-1)
    if r=='ISO':assert torch.equal(F,ref)
    audit={}
    for tag,z in temp.items():done[tag]['KL_T']=kld(ref,z).tolist()
    for mode in ('G','P'):
        a,b=temp['L'].double(),temp[mode].double()
        rf=k64(F,a)-k64(F,b);rt=k64(ref,a)-k64(ref,b)
        t=(P*(b-a)).sum(-1)+a.logsumexp(-1)-b.logsumexp(-1)
        diff=((T-P)*(a-b)).sum(-1)
        eps=torch.maximum(abs(t-rf),abs(rf-rt-diff))/(1.+abs(rf))
        mixed=(kld(F,a)-kld(F,b))-(kld(ref,a)-kld(ref,b))-diff
        assert float(eps.max())<=1.e-10 and torch.isfinite(mixed).all()
        audit[mode]=dict(RF64=rf.tolist(),RT64=rt.tolist(),offset=diff.tolist(),err64=eps.tolist(),err32=mixed.tolist())
    return audit
def s_check(res):
    e=res['00000'].double();allz=res['11111'].double()
    eq=e+sum(res[format(1<<i,'05b')].double()-e for i in range(5))
    z=eq-allz;z-=z.mean(-1,keepdim=True)
    return dict(KL_full_add=float(k64(allz,eq).mean()),KL_add_full=float(k64(eq,allz).mean()),
                gap_max=float(z.abs().max()),gap_rms=float(z.square().mean().sqrt()),sha=H(c.blob(eq)))
def drive(b,cal,steps,teacher,rawBF,job,j,stage,hist,geometry,logpath):
    global fold
    engine=Read(b,cal);p=b.p;fold=engine.fit11
    cache={};db={};records={};packets={};active_read={};b.back={};shunt={}
    times={};audits={};FB={};S={};native={};filetags={};tokens=Counter();begin=clock()
    for i,r in enumerate(steps):
        name0=name(r);kp=r['panel'];route=engine.route(r)
        full=generate(r);sk=route.signature;g=r['group'];a=r['donor'];imp=r['impl'];n=r['layout']
        prior=cache.get(sk)
        # A diagnostic/short pass can never masquerade as a full answer or vice versa.
        if prior is not None and full!=prior[1]:prior=None
        t=clock()
        if prior is not None:
            main=prior[0];rec=dict(db[main]);z=packets[main].to(teacher.device,non_blocking=False);alias=main
        else:
            mech.now=route.act
            try:
                rec,pz=logits(route,p,full)
                z=scores(pz)
            finally:mech.now=None
            assert z.shape==teacher.shape and torch.isfinite(z).all()
            if route.act is not None:
                count=sum(s['length']for s in rec['sequence'])+1
                rec['tracecheck']=mech.finish(route.act,count)
            if route.method!='hook':cache[sk]=(name0,full)
            alias=None
            if route.method!='hook':
                packets[name0]=z.detach().cpu()
            if j in (0,24) and full:rec['retokenized']=redo_text(p.model,rec)
        if full:
            assert rec['hist'][0]==hist[0] and rec['hist'][1]==key(p.seq(1,rec['first']['text']))
        else:assert rec['hist']==hist
        oldkl=rec.pop('kl',None)
        rec['kl']=kld(teacher,z).tolist()
        rec['kl64']=k64(teacher,z).tolist()
        rec['tag']=p.model.tag
        rec['fixed_history']=hist
        assert rec['sha'][:2]==[H(c.blob(zz))for zz in z]
        rec['fork']=diffs(rec,rawBF)
        db[name0]=rec
        if kp=='B':
            group=(g,r['background'])
            sub=FB.setdefault(group,{})
            sub[r['decoder']]=(z,rec)
            if len(sub)==6:
                kk,bb=map(dict,[[(d,u[0])for d,u in sub.items()],[(d,u[1])for d,u in sub.items()]])
                audits['.'.join(group)]=fb_check(group[1],teacher,kk,bb,geometry)
                del FB[group],kk,bb
            if stage=='P0'and group[1]=='ISO'and r['decoder']in ('L','G','P'):rec['E']=geometry['A22_K'+g]['iso'][r['decoder']]
        if n=='BF':identical(rec,rawBF,name0)
        if kp in ('A','A22','X'):
            native[kp,n,g,r['decoder'],r['mask'],r['scope']]=rec
            if r['decoder']=='ZERO':identical(rec,native[kp,n,g,'FIT','00','GLOBAL'],name0)
            if r['decoder']=='ZERO'and n=='21':identical(rec,native[kp,n,g,'C','10','GLOBAL'],name0)
        if kp in ('C1','C2') and a in ('LL','GG')and imp!='raw':
            if kp=='C1':oldrec=native['A',n,'-','FIT','01'if a=='LL'else'11','GLOBAL']
            else:oldrec=native['A22',n,g,'FIT'if a=='LL'else'CONST1','00'if a=='LL'else'10','GLOBAL']
            identical(rec,oldrec,name0)
        if kp=='C2' and a=='BL':
            oracle=native['A22',n,g,'ORACLE','10','GLOBAL']
            rec['oracle_check']=dict(same=all(rec[q]==oracle[q]for q in ('hist','first','own','sequence')),logits=rec['sha']==oracle['sha'],diff=diffs(rec,oracle),maxkl=max(abs(u-v)for u,v in zip(rec['kl'],oracle['kl'])))
        if kp=='S':
            S.setdefault(imp,{})[r['mask']]=z
        duration=clock()-t
        body=dict(record=rec,alias=alias,charge=route.receipt,elapsed=duration)
        records[name0]=body
        if kp!='B':save(logpath/'parts'/f'j{j:02d}'/(name0+'.json'),body)
        tokens[kp]+=int(alias is None)
        times[kp]=times.get(kp,0.)+duration
        if i+1==len(steps)or steps[i+1]['panel']!=kp:
            print('progress',job,j,b.cell,kp,i+1,round(clock()-begin,1),torch.cuda.max_memory_allocated()>>20,flush=True)
        if i%8==7 or i+1==len(steps):b.clearfiles()
    assert not FB
    for r in steps:
        if r['panel']=='B':save(logpath/'parts'/f'j{j:02d}'/(name(r)+'.json'),records[name(r)])
    if stage in ('P0','cross') and b.co=='rot':
        for k in range(len(b.pl['groups'])):
            for typ,orig in [('G','CONST1'),('L','FIT')]:
                ref=native['A22','12',str(k),orig,'10' if typ=='G'else '00','GLOBAL']
                comp=next(v for r in steps if r['panel']=='B'and r['background']=='RAW'and r['group']==str(k)and r['decoder']==typ for v in [records[name(r)]])
                assert comp['record']['sha'][:2]==ref['sha'][:2]
                if k in REP.get(b.tag,[]):identical(comp['record'],ref,('B raw',k,typ))
    if stage=='S':
        for mask in S['copy']:
            assert torch.equal(S['copy'][mask],S['switch'][mask])
        shunt={k:s_check(v)for k,v in S.items()}
    assert len(records)==len(steps)
    return dict(records=records,physical=dict(tokens),times=times,checks=audits,additive=shunt,geometry=geometry,IO=dict(b.stat),elapsed=clock()-begin)
def pagejob(m,d,job,j,cal,stage,source):
    global fold
    torch.cuda.reset_peak_memory_stats();st=clock();tag=m.tag
    if stage in ('P0','cross'):
        rec=bank_row(job,m,j)
        save(bankjob(job,j),rec)
        bank=job
    else:
        bank=source
    p,ref,archive_sha=bind(m,j,bank)
    hist=[key(t)for t in p.histories()]
    assert ref['sealed']<utc()
    rawBF,ts=older.single(p,p.full,baseline(p),'0',{},native=True)
    z=scores(ts)
    rawBF['kl']=kld(z,z).tolist()
    rr={}
    if stage=='P0':
        views=[x.watch(p,t)for t in p.histories()]
        caps=[t[1]for t in views]
        assert all(torch.equal(q[0],ts[i])for i,(q,cap)in enumerate(views)),('teacher',tag,j)
    for co in codeclist(tag):
        cell=tag+'_'+co;steps=arms(cell,stage)
        if not steps:continue
        b=Bank(bank,p,ref,co);b.bf=ref['BF'];b.back={}
        geom={}
        if stage=='P0'and co!='kivi':
            geom=Read(b,cal[cell]).geo(caps,d/'geo'/cell/f'j{j:02d}',hist)
            print('geo',tag,j,co,len(geom),round(clock()-st,1),flush=True)
            b.memo.clear();b.clearfiles()
        rr[cell]=drive(b,cal[cell],steps,z,rawBF,job,j,stage,hist,geom,d)
        del b
    elapsed=clock()-st
    return dict(j=j,tag=tag,src=p.src,archive=archive_sha,history=hist,qids=[v['id']for v in p.qs],cells=rr,elapsed=elapsed,peak=torch.cuda.max_memory_allocated(),end=utc(),bank=bank)

def signature(z,fields):
 return key([z[k]for k in fields])
def assert_page(rec,stage,p):
    results=rec['cells'];tag=rec['tag']
    want={tag+'_'+co for co in codeclist(tag)if arms(tag+'_'+co,stage)}
    assert want and set(results)==want
    for c,v in results.items():
        steps=arms(c,stage)
        assert {name(r)for r in steps}==set(v['records'])
        for r in steps:
            item=v['records'][name(r)];z=item['record']
            if item['alias']is not None:
                oo=v['records'][item['alias']]
                assert all(item['charge'][k]==oo['charge'][k]for k in ('effective_blocks','sha','method','shift'))
            if generate(r):
                assert len(z['sequence'])==2
                for h,x in enumerate(z['sequence']):
                    y=z[('first','own')[h]]
                    assert x['ids'][:len(y['ids'])]==y['ids']and x['length']==len(y['ids'])+int(y['eos'])and (y['eos']or x['length']==24)
            assert 'kl'in z
    return True
def confirmP1(st,tag,j):
    g=rd(D/'P1.gate.json')
    assert g[st]is True
    source=g['primary'][tag][str(j)]
    p=D/'jobs'/source/f'i{j:02d}.json'
    fileok(p,g['source_sha'][tag][str(j)])
    return source
def check_identity(j,tag,rec,stage):
    # Deployment aliases never cross method/arm implementations except for truly identical native paths.
    if stage not in ('S','D'):return
    source=confirmP1(stage,tag,j)
    base=rd(D/'jobs'/source/f'i{j:02d}.json')
    assert rec['archive']==base['archive']and rec['history']==base['history']
    for cell,v in rec['cells'].items():
        other=base['cells'][cell]['records']
        for r in arms(cell,stage):
            if stage=='S':
                if r['mask']not in ('00000','11111'):continue
                for impl in ('res','shift'):
                    d='LL'if r['mask']=='00000'else'GG'
                    prior=[u for u in arms(cell,'P0')if u['panel']=='C2'and u['impl']==impl and u['donor']==d and u['group']==r['group']][0]
                    identical(v['records'][name(r)]['record'],other[name(prior)]['record'],name(r))
            else:
                if r['donor']not in ('LL','GG','F'):continue
                k={'LL':'L','GG':'G','F':'T'}[r['donor']]
                prior=[u for u in arms(cell,'P0')if u['panel']=='B'and u['group']==r['group']and u['background']=='ISO'and u['decoder']==k][0]
                identical(v['records'][name(r)]['record'],other[name(prior)]['record'],name(r))
@torch.no_grad()
def run(job,tag,stage,lo,hi):
    import freeze12
    assert job.isalnum()and stage in ('P0','cross','D','S')
    d=D/'jobs'/job;d.mkdir()
    cal=freeze12.execution()
    positions=ORDER[int(lo):int(hi)]
    if stage=='cross':assert positions==[0,24]
    if stage in ('S','D'):confirmP1(stage,tag,positions[0])
    if stage=='P0'and not set(positions).issubset({0,24}):
        cross=rd(D/'audit/cross.pass.json')
        assert set(cross['tags'])==set('BENMQ') and cross['passed']
    m,meta=setup(tag)
    save(d/'env.json',dict(**meta,argv=sys.argv,stage=stage,pages=positions,lock=hfile(D/'execution.lock.json'),runner=hfile(__file__)))
    for j in positions:
        trace=D/'jobs'/job/f'i{j:02d}.json';assert not trace.exists()
        src=confirmP1(stage,tag,j)if stage in ('S','D')else None
        try:
            rec=pagejob(m,d,job,j,cal,stage,src)
            assert_page(rec,stage,j)
            check_identity(j,tag,rec,stage)
            rec.update(job=job,stage=stage,env=hfile(d/'env.json'))
            sha=save(trace,rec)
            acts={n:key(k)for u in rec['cells'].values()for n,k in u['records'].items()}
            for k,v in acts.items():
                assert hfile(d/'parts'/f'j{j:02d}'/(k+'.json'))==H(json.dumps(next(x['records'][k]for x in rec['cells'].values()if k in x['records']),separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda x:x.item()).encode())
            save(d/f'i{j:02d}.done.json',dict(sha=sha,j=j,n=len(acts),actions=acts,finished=utc()))
            print('page',job,j,len(acts),round(rec['elapsed'],2),rec['peak']>>20,flush=True)
            del rec
        except BaseException as e:
            save(d/f'failed{j:02d}.json',dict(error=type(e).__name__,utc=utc(),stage=stage,page=j,details=str(e)[:600]))
            raise
    print('complete',job,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
