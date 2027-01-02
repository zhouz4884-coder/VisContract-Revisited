import sys
for name in ['readops','jobs17','case17']:sys.modules.pop(name,None)
from jobs17 import *
from case17 import *
e=Model(model)
sel=rd('runtime/cal_'+model.tag+'.json')
for mode,idx in job['cases']:
    x=derive(json.loads(Path('input/cal_facts.jsonl').read_text().splitlines()[idx]),mode)
    arms=MAIN+LOCAL+SENSITIVE if mode=='letter' else TRANSFER
    obj=measure(e,x,arms,sel,True)
    dest=Path('private')/job['label']/model.tag/(mode+str(idx)+'.json')
    put(dest,obj)
    print('ok',mode,len(obj['obs']),round(obj['diag']['sec'],1),torch.cuda.max_memory_allocated(),flush=True)
