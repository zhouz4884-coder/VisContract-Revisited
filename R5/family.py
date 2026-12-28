"""Load one checkpoint once; execute the explicitly named studies in order with separated outputs."""
import json,sys,time,torch
from pathlib import Path
import adapters3 as ad
sys.modules['adapters']=ad
import scan,evaluate,choose_checked as choose
def run(case,ns,args):
    mod='tasks' if case in ('task','patch') else case
    if mod=='tasks':
        import tasks
        driver=tasks
    else:driver={'cal':scan,'val':evaluate}[case]
    argv=[driver.__name__+'.py']+args
    if case=='cal':argv+=['cal','0','12']
    if case=='val':argv+=['B16']
    sys.argv=argv
    if case=='cal' or case=='val':driver.main()
    else:driver.main(case)
    if case=='cal':choose.emit(args[0])
    print('stage_end',args[0],flush=True)
def main():
    job,model,ident,plan=sys.argv[1:5]
    folder=Path(job);folder.mkdir(exist_ok=False)
    st=time.time()
    net,proc=ad.load(model)
    def reused(n):
        assert n==model
        return net,proc
    ad.load=reused
    ad.write(folder/'env.json',dict(**ad.identity(net),driver=ad.sha(__file__),argv=sys.argv))
    for stage in plan.split(','):
        import os
        if stage=='chart':
            args=['Chart'+ident,model,'Cal'+ident]
            os.environ['R5_STUDY']='chart:128:0'
            run('task',net,args)
            os.environ.pop('R5_STUDY')
            print('stage_end',args[0],flush=True)
            continue
        if stage=='cal':args=['Cal'+ident,model]
        if stage=='val':args=['Val'+ident,model,'Cal'+ident]
        if stage in ('task','patch'):args=[stage.capitalize()+ident,model,'Cal'+ident]
        run(stage,net,args)
    print('finished',plan,round(time.time()-st,1))
if __name__=='__main__':main()
