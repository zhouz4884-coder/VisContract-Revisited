from jobs17 import *
from support17 import inputs
from case17 import PANELS
def equality(old,new):
    a,b=old['obs'],new['obs']
    assert len(a)==len(b)
    assert old['diag']['prefix']==new['diag']['prefix']
    for u,v in zip(a,b):
        assert u==v,('replay mismatch',u['arm'],u['r'],u['w'])
def worker(m,cfg):
    tag=m.tag;lp='formal/lock_L.json'if tag=='L'else 'formal/lock.json'
    assert digest(lp)==cfg['lock']
    lock=rd(lp)
    for f,h in lock['files'].items():assert digest(f)==h,f
    for f,h in lock['models'][tag]['refs'].items():assert digest(f)==h,f
    assert digest('private/natural/panels.jsonl')==lock['real_digest']
    for f,h in lock['material'].items():assert digest('input_b/'+f)==h
    cal=rd('runtime/cal_'+tag+'.json');e=Model(m)
    tok=rd('runtime/tokens_'+tag+'_b.json')
    root=Path('out')/tag
    for panel in cfg['panels']:
        spec=lock['panels'][panel]
        assert spec['arms']==PANELS[panel]
        p='formal/'+panel+'_prediction.jsonl'
        assert digest(p)==spec['prediction']
        plans=[json.loads(l)for l in Path(p).read_text().splitlines()]
        dest=root/panel;inputs0=inputs(panel)
        assert len(plans)==len(inputs0)==spec['n']
        start=time.monotonic()
        rep=cfg['repeat']
        for j,x in enumerate(inputs0):
            if rep and j%8!=0:continue
            assert plans[j]['source_sha']==hashlib.sha256(dump(x).encode()).hexdigest()
            name=dest/'rows'/(x['pid']+'.json')
            proof=dest/'repeats'/(x['pid']+'.json')
            if (proof if rep else name).exists():continue
            try:
                data=measure(e,x,spec['arms'],cal,j%8==0,'10'in spec['arms'])
                st=tok[panel]['signatures'][j]
                assert data['diag']['prefix']==hashlib.sha256(dump(st+[cal['layer']]).encode()).hexdigest()
                data['time']=time.time();data['lock']=cfg['lock']
                if not rep:
                    put(name,data)
                else:
                    equality(rd(name),data);put(proof,dict(file=digest(name),n=len(data['obs']),time=time.time()))
                print(panel,'repeat'if rep else 'main',j+1,'/',len(inputs0),round(time.monotonic()-start,1),round(data['diag']['sec'],1),flush=True)
            except Exception:
                f=root/'failures.jsonl'
                with f.open('a')as log:log.write(dump(dict(time=time.time(),panel=panel,j=j,trace=traceback.format_exc()))+'\n')
                raise
        if not rep:
            f=dest/'observations.jsonl'
            if not f.exists():
                tmp=dest/('partial'+str(os.getpid()))
                with tmp.open('xb')as fh:
                    for row in inputs0:
                        obj=rd(dest/'rows'/(row['pid']+'.json'))
                        assert obj['lock']==cfg['lock'] and obj['time']>lock['at']
                        for z in obj['obs']:fh.write((dump(z)+'\n').encode())
                os.link(tmp,f);tmp.unlink()
            seal=dest/'complete.json'
            if not seal.exists():
                put(seal,dict(tag=tag,panel=panel,sha=digest(f),n=len(inputs0),pred=digest(p),arms=spec['arms'],
                    first=min(rd(dest/'rows'/(x['pid']+'.json'))['time'] for x in inputs0),lock=cfg['lock'],time=time.time(),
                    peak=torch.cuda.max_memory_allocated()))
        else:
            assert digest(dest/'observations.jsonl')==rd(dest/'complete.json')['sha']
            assert len(list((dest/'repeats').glob('*.json')))==len(inputs0[::8])
    print('DONE',cfg['repeat'],cfg['panels'],flush=True)
if __name__=='__main__':worker(model,job)
