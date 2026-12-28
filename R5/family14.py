"""Load one checkpoint once; execute the explicitly named studies in order with separated outputs."""
import json,sys,time,torch
import bank
_old_expand=bank.expand
def expand(z,m,b,g,key,ids=None):
    if key or (z.size(-1)*(8//b))%g==0:return _old_expand(z,m,b,g,key,ids)
    if ids is not None:z=z.index_select(1,ids);m=m.index_select(1,ids)
    u=bank.unpack_codes(z,b).float();idx=torch.arange(u.size(-1),device=u.device)//g;meta=m.index_select(-2,idx).float()
    return (meta[...,0]+u*meta[...,1]).to(bank.DT)
bank.expand=expand
from pathlib import Path
import adapters3 as ad
sys.modules['adapters']=ad
import scan,evaluate,choose_checked as choose
def run(case,ns,args):
    mod='tasks' if case in ('task','patch') else case
    if mod=='tasks':
        import tasks_long as tasks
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
        if stage=='robust':
            import robust
            sys.argv=['robust.py','Robust'+ident,model,'Cal'+ident]
            robust.main()
            print('stage_end','Robust'+ident,flush=True)
            continue
        if stage=='codeqa':
            import codeqa3 as codeqa
            sys.argv=['codeqa3.py','Code'+ident,model,'Cal'+ident]
            codeqa.main()
            print('stage_end','Code'+ident,flush=True)
            continue
        if stage=='source':
            import source2 as source
            sys.argv=['source2.py',('SourceFix' if ident=='L' else 'Source')+ident,model,'Cal'+ident]
            source.main()
            print('stage_end',('SourceFix' if ident=='L' else 'Source')+ident,flush=True)
            continue
        if stage=='posterior':
            import posterior
            sys.argv=['posterior.py','Post'+ident,model]
            posterior.main()
            print('stage_end','Post'+ident,flush=True)
            continue
        if stage=='reversal':
            import reversal
            sys.argv=['reversal.py','Reverse'+ident,model,'Cal'+ident]
            reversal.main()
            print('stage_end','Reverse'+ident,flush=True)
            continue
        if stage=='precision':
            import precision
            sys.argv=['precision.py','Precision'+ident,model]
            precision.main()
            print('stage_end','Precision'+ident,flush=True)
            continue
        if stage=='flow':
            import flow
            sys.argv=['flow.py','Flow'+ident,model,'Cal'+ident]
            flow.main()
            print('stage_end','Flow'+ident,flush=True)
            continue
        if stage=='cover':
            import cover
            sys.argv=['cover.py','Cover'+ident,model,'Cal'+ident]
            cover.main()
            print('stage_end','Cover'+ident,flush=True)
            continue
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
