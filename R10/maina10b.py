"""A2, A3 and theory on the same pinned rows. No labels. One independent file per deployable treatment."""
import aa10,aa10_native,aa10_same,archive
from theory10 import *
def cal(tag,folder):
    d=Path(folder);m=rd(d/'cal.lock.json')
    assert m['protocol']==digest('protocol.lock.json')and m['tag']==tag
    assert all(digest(d/k)==h for k,h in m['digests'].items())
    return m
def policy(tag,b,choice):
    spec=W['spec'][tag];data=spec['initial'][b]
    J,F,R=data['J'],data['F'],data['R']
    ans={}
    for name,v in [('J',J),('F',F)]:
        for mode in ['LS','IP','NORM','CONST12','IP12','L'+str(choice)]+(['R','OTHER']if b=='1.25'else[]):
            ans[name+'_'+mode]=(v,mode,R)
    if tag in 'BM'and b=='1.25':
        r=[[f[0]if i in R else q[0],q[1]]for i,(q,f)in enumerate(zip(J,F))]
        o=[[q[0]if i in R else f[0],f[1]]for i,(q,f)in enumerate(zip(J,F))]
        for k,z in [('addK',r),('rest',o)]:
            for m in ['LS','IP']:ans[k+'_'+m]=(z,m,R)
    return ans
def deployment(p,pk):
    # Fixed 17 rows, duplicate full row is an exact control. No padding between unrelated pages.
    K=list(pk);answers={};batches=[]
    for j in range(0,len(K),15):
        keys=K[j:j+15];g={'full':(p.start,p.full)}
        g.update({k:pk[k]for k in keys})
        for k in range(len(g),17):g['dup'+str(k)]=g['full']
        yy,logs=basic(p,g)
        assert yy['dup16']==yy['full']
        answers.update({k:yy[k]for k in keys})
        if not j:answers['full']=yy['full']
        batches.append(dict(names=keys,**logs))
    return answers,batches
def encode(p,folder,choices):
    sh=Shelf(p);records={}
    for b in ('1.25','1.5'):
        plans=policy(p.model.tag,b,choices[b])
        records[b]=pack_forward(p.model,sh,plans,folder)
        fees=[u['bytes']for n,u in records[b].items()if n.startswith(('J_','F_'))]
        assert min(fees)==max(fees)
        if 'addK_LS'in records[b]:
            a=records[b];assert a['addK_LS']['bytes']+a['rest_LS']['bytes']==2*fees[0]
    return records,sh.columns
def one(m,j,d,lk):
    t0=clock();folder=d/'files'/str(j)
    p=base(m,j);rec,cols=encode(p,folder,lk['choice']);t=clock()
    p=enrich(p);tag=m.tag
    if j<24:
        old=rd(safe(f'R9/Factor{tag}/i{j:04d}.json'))
        for b,objs in rec.items():
            cap=int(W['spec'][tag]['initial'][b]['cap'])
            for n,member in [('J','old'),('F','floor')]:
                for rule,k in [('LS','ls'),('IP','all'),('NORM','norm')]:
                    u=objs[n+'_'+rule];v=old['files'][str(cap)+'-'+member+'_'+k]
                    assert u['sha']==v['sha']and u['bytes']==v['bytes'],('codec regression',tag,j,n,k)
    sh=Shelf(p);metrics=[]
    for turn,x in enumerate(p.histories()):
        z,captured=watch(p,x);layouts={b+'_'+name:v[name]for b,v in W['spec'][tag]['initial'].items()for name in ('J','F')}
        st,_=measure(p,sh,captured,layouts,1,turn)
        metrics.extend(st)
    t2=clock();del sh
    result={};audit=j==0 or j in W['spec'][tag]['legacy_differences'][:1]
    for b,objs in rec.items():
        t3=clock();pk={};aliases={};memo={}
        for k,z in objs.items():
            token=(z['sha'],z['rule']=='CONST12')
            if token not in aliases:aliases[token]=k
            pack,logical=read_pk(m,z,folder,memo);location(p,pack,logical)
            pk[k]=pack
        t4=clock()
        scores,btimes=deployment(p,{k:pk[k] for k in aliases.values()})
        names={k:aliases[(z['sha'],z['rule']=='CONST12')]for k,z in objs.items()}
        vals={k:scores[q]for k,q in names.items()};vals['full']=scores['full']
        packs={v:{s:pk[v+'_'+s.upper()]for s in ('ls','ip')}for v in ('J','F')}
        t5=clock();arms={}
        if b=='1.25'or m.tag in 'BM':
            aa=aa10.run_page(p,packs,scope='all',audit=audit)
            t6=clock()
            if audit:ns=aa10_same.run_page(p,packs,scope='all',audit=True,mask_dtype='bf16')
            else:ns=aa10_native.run_page(p,packs,scope='all',mask_dtype='bf16')
            arms=dict(a=aa,nshift=ns,aa_s=t6-t5,nshift_s=clock()-t6)
        else:
            z0=aa10._teacher(p,*p.histories(),1);single={}
            for k,v in packs.items():
                for mode,packet in v.items():
                    label=k+'_'+mode.upper()
                    single[label]=aa10._run(p,aa10._replay(p,[packet]),[label],*p.histories(),False,z0)['answers'][label]
            arms=dict(single=single)
        result[b]=dict(files=objs,names=names,answers=vals,batches=btimes,read_s=t4-t3,deploy_s=t5-t4,**arms)
    return dict(j=j,index=p.idx,src=p.src,qids=p.meta['qids'],N=p.N,s=p.s,hist=list(map(key,p.histories())),
      encode_s=t-t0,geometry_s=t2-t,sec=clock()-t0,peak=torch.cuda.max_memory_allocated(),metrics=metrics,columns=cols,results=result)
@torch.no_grad()
def run(job,tag,caldir,lo='0',hi='48'):
    lk=cal(tag,caldir);d=Path(job);d.mkdir()
    torch.backends.cuda.matmul.allow_tf32=False;m=make_model(tag)
    write(d/'env.json',dict(**stamp(m),cal=digest(Path(caldir)/'cal.lock.json'),removed=archive.strip(m),scope='global',lo=lo,hi=hi))
    for j in range(int(lo),int(hi)):
        torch.cuda.reset_peak_memory_stats()
        out=one(m,j,d,lk)
        write(d/f'i{j:04d}.json',out)
        print(j,out['index'],round(out['sec'],2),out['peak']>>20,flush=True)
        if j in (0,3,23):print('verified through',j,flush=True)
    print('completed',job)
if __name__=='__main__':run(*sys.argv[1:])