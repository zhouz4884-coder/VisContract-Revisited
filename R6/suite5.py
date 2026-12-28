"""One model instance, multiple disjoint stages. Keep output labels immutable."""
import sys,time,json,os,subprocess
from pathlib import Path
def main():
    job,key,stages=sys.argv[1:4]
    import prior
    repo=prior.plan(key)['repo']
    start=time.time()
    if key not in ('G','H'):
        lock=Path('models')/repo/'verified.manifest'
        print('waiting for exact weights',repo,flush=True)
        while not lock.exists():
            assert time.time()-start<4*3600
            time.sleep(8)
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    for _ in range(120):
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True))
        if free>=22200:break
        time.sleep(10)
    assert free>=22200
    import engine4 as engine
    sys.modules['engine']=engine
    import run,audit,torch,gc
    model=engine.Model(key)
    def reuse(k):
        assert k==key
        return model
    engine.Model=reuse;run.Model=reuse;audit.Model=reuse
    for stage in stages.split(','):
        target=stage+('Fix'if key=='B'else '')+key
        assert not Path(target).exists()
        sys.argv=[stage+'.py',target,key]
        if stage=='Check':
            engine.smoke(target,key)
            rec=[json.loads(p.read_bytes())for p in Path(target).glob('i*.json')]
            assert max(e['kl']for e in rec)<.2,rec
        elif stage=='Audit':audit.main()
        elif stage=='Main':run.main()
        elif stage=='Price':
            import valuation
            valuation.Model=reuse
            valuation.main()
        else:raise ValueError(stage)
        if stage=='Audit':
            for f in Path(target).glob('i*.json'):
                v=json.loads(f.read_bytes())
                print('audit',v['qid'],v['tests']['high']['direct'],flush=True)
                assert v['tests']['high']['direct']['kl']<.15
        print('stage_end',target,flush=True)
        gc.collect();torch.cuda.empty_cache()
    print('finished',job,round(time.time()-start,1))
if __name__=='__main__':main()