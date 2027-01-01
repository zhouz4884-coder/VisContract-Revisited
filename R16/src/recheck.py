"""Paired same-slot repeat. All six core arms are replayed on ALL complete parent blocks.
No truth is used. The input unit is one quartet and its four independent queries, not mixed parents.
"""
from panels16 import *
def repeat(m,job,split,variant):
    folder=Path('out')/('formal_'+m.tag)/(split+'_'+variant)
    assert (folder/'core.complete').exists()
    dst=folder/'replay';dst.mkdir(exist_ok=True)
    groups=panels(split)
    q=Routine(m,'mixed' if variant=='image' else 'text','replay')
    for j,(key,items)in enumerate(groups.items()):
        loc=dst/('_'.join(key)+'.json')
        if loc.exists():continue
        main=read(folder/'main'/loc.name)
        q.bind(items,variant)
        q.build('main' if split=='dev' else 'core',False,False)
        n=0
        for arm,r in q.data.items():
            other=[v for v in main['obs']if v['arm']==arm]
            same(other,r);n+=len(r)
        assert n==(40 if split=='dev'else 24)
        write(loc,dict(matched=n,source=sha(folder/'main'/loc.name),time=time.time()))
        if (j+1)%32==0:print('repeat',split,variant,j+1,len(groups),flush=True)
    if not (folder/'repeat.complete').exists():write(folder/'repeat.complete',dict(cells=len(groups)*4,all_arms=len(groups)*(40 if split=='dev'else 24)))
if __name__=='__main__':
    assert sha(('formal/lock_L.json' if model.tag=='L'else'formal/lock.json'))==job['lock']
    for f,h in read(('formal/lock_L.json' if model.tag=='L'else'formal/lock.json'))['files'].items():assert sha(f)==h
    for row in job['repeat']:repeat(model,job,*row)
