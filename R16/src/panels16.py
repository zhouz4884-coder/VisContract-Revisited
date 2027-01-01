from run16 import *
import io,traceback
def savegame(r,dir0,stem,eligible):
    obj=r.collect();obj['done']=time.time()
    if not eligible:obj['pred']=[]
    if r.geo:
        dest=dir0/(stem+'.npz')
        buf=io.BytesIO()
        np.savez(buf,ids=np.array([i['id'] for i in r.raw]),**{key+'_'+field:v for key,g in r.geo.items()for field,v in g.items()})
        if dest.exists():
            with np.load(dest)as old,np.load(io.BytesIO(buf.getvalue()))as fresh:
                for k in fresh:assert np.array_equal(fresh[k],old[k])
        else:publish(dest,buf.getvalue())
    write(dir0/(stem+'.json'),obj)
def same(n1,n2):
    for a,b in zip(n1,n2,strict=True):
        for key in ['id','tokens','scores','outside','outside_id','stopped','input_sha','first_id']:
            assert a.get(key)==b.get(key),('mismatch',key,a['arm'],a['parent'])
def concat(files,dest):
    if dest.is_file():return
    t=dest.with_suffix(dest.suffix+'.'+str(os.getpid())+'.part')
    with t.open('xb')as f:
        for item in files:f.write(line(item).encode())
    os.link(t,dest);t.unlink()
def linkgeo(f,path):
    if path.exists():return
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():os.link(f,path)
def execute(m,job,split,variant,stage,root,cap=None):
    tag=m.tag
    data=panels(split);deep=layerset(data)
    firsts={s[0]for s in subsets(data).values()}
    modality={'image':'mixed','full':'full-image'}.get(variant,'text')
    d=root/(split+'_'+variant)
    base=Routine(m,modality,root.name+'-'+split+'-'+variant)
    keys=[k for k in data if not cap or k[0] in deep]
    count=len(keys)
    def loop(work,gen):
        loc=d/work;loc.mkdir(parents=True,exist_ok=True)
        start=time.time()
        for index,k in enumerate(keys):
            stem='_'.join(k);destination=loc/(stem+'.json')
            if destination.exists():continue
            p,label=k
            phase=gen(p)
            base.bind(data[k],variant)
            recheck=p in firsts and phase in ('predict','deep','main','core')
            base.build(phase,p in deep,recheck)
            if work=='main':
                initial=read(d/'source'/(stem+'.json'))
                same(initial['obs'],base.data['N'])
                base.diagnostics['N']=[r['arms']['N']for r in initial['diag']]
                if 'N'in base.geo:raise ValueError('N is saved in source, not in main')
            savegame(base,loc,stem,eligible=p in deep)
            if (index+1)%8==0 or index==0 or index+1==count:
                print('advance',split,variant,work,index+1,'/',count,'sec',round(time.time()-start,1),flush=True)
        return [loc/('_'.join(k)+'.json')for k in keys]
    if stage=='predict':
        records=loop('source',lambda p:'predict')
        for f in records:linkgeo(f.with_suffix('.npz'),d/'geo'/f.with_suffix('.npz').name)
        path=d/'predictions.lock.jsonl'
        concat((x for f in records for x in read(f)['pred']),path)
        if not (d/'before.json').exists():
            write(d/'before.json',dict(locked=time.time(),pred=sha(path),source={f.name:sha(f)for f in records}))
    elif stage=='core':
        before=read(d/'before.json');assert before['pred']==sha(d/'predictions.lock.jsonl')
        for f,h in before['source'].items():assert sha(d/'source'/f)==h
        records=loop('main',lambda p:'deep' if p in deep and split=='dev' and variant=='text' else 'main' if split=='dev' else 'core')
        for f in records:
            if not f.with_suffix('.npz').is_file():continue
            gfile=d/'geo'/f.with_suffix('.npz').name
            full=d/'geo_all'/gfile.name
            if full.exists():continue
            with np.load(f.with_suffix('.npz')) as g,np.load(gfile)as a:
                assert np.array_equal(g['ids'],a['ids'])
                buf=io.BytesIO();np.savez(buf,**dict(a),**{k:g[k]for k in g if k!='ids'})
                publish(full,buf.getvalue())
        for f in records:linkgeo(d/'geo'/f.with_suffix('.npz').name,d/'geo_all'/f.with_suffix('.npz').name)
        concat((x for f in records for x in read(f)['obs']),d/'observations.jsonl')
        concat((x for f in records for x in read(f)['diag']),d/'diagnostics.jsonl')
        assert before['locked'] < min(read(f)['done']for f in records)
    else:
        records=loop('extra',lambda p:stage)
        concat((x for f in records for x in read(f)['obs']),d/'variants.jsonl')
        concat((x for f in records for x in read(f)['diag']),d/'diagnostics.jsonl')
    if not (d/(stage+'.complete')).exists():
        write(d/(stage+'.complete'),dict(time=time.time(),count=count,peak=torch.cuda.max_memory_allocated()))
    print('verified',d,stage,count,flush=True)
def dispatch(m,job):
    root=Path('out')/(job['ver']+'_'+m.tag)
    root.mkdir(exist_ok=True)
    for stage in job['tasks']:
        label=stage[0]+'_'+stage[1]+'_'+stage[2]
        try:
            execute(m,job,*stage[:3],root,cap=stage[3]if len(stage)>3 else None)
        except Exception:
            fp=root/'failures.jsonl'
            with fp.open('a')as f:f.write(line(dict(time=time.time(),stage=label,trace=traceback.format_exc())))
            raise
