"""Crossover at a fixed writer. A readable row is not an extra storage copy."""
from pathlib import Path
import json,sys,time,math
import numpy as np,torch
from engine4 import Model,Read,iterate,info,write,digest
def design(key):
    env=Path('../R6/Price'+('Fix' if key=='B' else '')+key+'/env.json')
    x=json.loads(env.read_bytes());v=x['prior'];a,s=v['sources']['global'][-2:]
    assert v['price'][a]==v['price'][s]
    C=[j for j,i in enumerate(v['owner'])if i==s]
    assert v['owner'].count(a)==1 and s==C[0]
    scores=np.mean([c['read']for c in x['cal']],0)
    peak=max(C[1:],key=lambda j:scores[j])
    assert [a,s,peak,C[-1]]==dict(N=[14,19,24,29],M=[14,19,29,34],B=[9,14,24,34],E=[17,23,29,41])[key]
    thin=[a]+C
    acts=dict(full=[],thin=thin,prev=C,writer=[j for j in thin if j!=s],peak=[j for j in thin if j!=peak],end=thin[:-1],shared=[a],without_peak=[a,peak])
    for j in C[1:-1]:
        if j!=peak:acts['r'+str(j)]=[i for i in thin if i!=j]
    acts['duplicate']=acts['peak']
    return dict(calibration=digest(env),scores=scores.tolist(),consumers=C,prev=a,owner=s,selected=peak,actions=acts)
@torch.inference_mode()
def run(name,key):
    plan=design(key);arms=plan['actions']
    d=Path(name);d.mkdir(exist_ok=False);m=Model(key)
    write(d/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,protocol=digest('读者验证.md'),design=plan))
    st=time.time();j=0
    for t in ['doc','chart']:
        for r in iterate(t,0,96):
            p=m.capture(r);p.check()
            assert p.suffix.size(1)<65
            obj=Read(p,list(arms.values()))
            z,y=obj.generate()
            assert torch.equal(z[list(arms).index('peak')],z[-1])and y[list(arms).index('peak')]==y[-1]
            if not j%96:
                zz,yy=obj.generate();assert torch.equal(z,zz)and y==yy
            rec=dict(task=t,index=r['ix'],qid=r['qid'],src=p.src,inputs=info(p),answers=dict(zip(arms,y)),duplicate=True,
                     native=m.native(m.prepare(r)[0])if not j%12 else None,top_same=int(p.native_score.argmax()==z[0].argmax()))
            write(d/f'i{j:04d}.json',rec)
            j+=1;print(j,t,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',j)
if __name__=='__main__':run(*sys.argv[1:])