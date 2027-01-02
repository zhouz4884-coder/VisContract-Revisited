import sys
for name in ('jobs17','support17','readops'):sys.modules.pop(name,None)
from jobs17 import *
from support17 import inputs
e=Model(model)
sel=rd('runtime/cal_'+model.tag+'.json')
tag=model.tag
if job['stage']=='power':
    arm=['00','Wnative','11']
    raw=[]
    for n,x in enumerate(map(json.loads,Path('input/cal_facts.jsonl').read_text().splitlines())):
        x=derive(x,'letter')
        obj=measure(e,x,arm,sel,False,False)
        hit=[]
        for rec in obj['obs']:
            if rec['arm']!='11':continue
            for h,ans in enumerate(rec['answers']):
                forecast=3+P[rec['w']][P[rec['r']].index(h)]
                v=ans.strip() if rec['stopped'][h] else ''
                hit.append(1 if v==x['values'][forecast]else(-.5 if v in x['values'][3:]else 0.))
        assert len(hit)==108
        raw.append(float(np.mean(hit)))
    put('runtime/power_'+tag+'.json',dict(n=len(raw),sigma=float(np.std(raw,ddof=1))))
    print('power sd',np.std(raw,ddof=1),flush=True)
if job['stage']=='token':
    status={}
    for st in ['letter','number','xfer','offset','offset_same','boxquery','natural','deep']+([]if tag=='L'else['image','blank']):
        signs=[];issues=[];lengths=[]
        for j,x in enumerate(inputs(st)):
            try:
                direct=st=='boxquery'
                o=render(model,x,[read_order(x,r)for r in range(6)],'r',direct)
                p=render(model,x,[write_order(x,r)for r in range(6)],'w',direct)
                assert o.q==p.q and torch.equal(o.pre[:,o.v0:],p.pre[:,p.v0:]) and o.slots==p.slots
                signs.append((o.signature,p.signature))
                lengths.append(o.n+max(map(len,o.q)))
            except Exception as err:
                issues.append([x['pid'],type(err).__name__,str(err)[:76]])
        print(st,len(signs),len(issues),max(lengths,default=0),issues[:3],flush=True)
        status[st]=dict(count=len(signs),errors=issues,signatures=signs,lengths=lengths)
    put('runtime/tokens_'+tag+'_'+job['version']+'.json',status)
