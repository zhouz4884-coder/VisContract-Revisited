"""Supplementary engineering control. The locked arm norm may choose itself for w=r.
Use the farthest non-self reader context for each physical K writer, not an answer.
Match that unrelated direction to each of the six real motion sizes. Preserve raw zeros.
"""
from jobs17 import *
from support17 import inputs
from loader17 import load
from loader_L import load as third
def run(t):
    m=(third if t=='L'else load)(t)
    engine=Model(m)
    path=Path('private/strength_'+t)
    stamp=time.monotonic()
    for ix,x in enumerate(inputs('deep')):
        dest=path/(x['pid']+'.json')
        if dest.exists():continue
        old=rd('out/'+t+'/letter/rows/'+x['pid']+'.json')
        r=render(m,x,[read_order(x,j)for j in range(6)])
        w=render(m,x,[write_order(x,j)for j in range(6)],'w')
        src=engine.encode(w);base=engine.encode(r)
        slots=r.slots[x['focus']]
        observations=[];motion=[];before=[];ratios=[];missed=[];same=[];perhead=[]
        for a in range(6):
            recv=take(base,[a]*6)
            rot=[]
            for i,(k,v)in enumerate(base):
                mag=(k[:,:,slots].float()-k[a:a+1,:,slots].float()).square().flatten(1).sum(-1)
                mag[a]=-1
                idx=int(mag.argmax())
                assert idx!=a
                rot.append((k[idx:idx+1].expand_as(k),v))
            match_state,norm=transplant(recv,rot,slots,normref=src)
            raw,goal=transplant(recv,src,slots)
            identity,same_size=transplant(recv,base,slots,normref=src)
            assert float(same_size[a])==0
            assert torch.equal(raw[0][1],match_state[0][1])
            motion+=norm.tolist();before+=goal.tolist();same+=same_size.tolist()
            gaps=lambda ref:torch.stack([(f[0][:,:,slots].float()-q[0][:,:,slots].float()).flatten(1).norm(dim=-1)for f,q in zip(ref,recv)])
            target=gaps(raw);actual=gaps(match_state)
            ratios.extend((norm/goal.clamp_min(1e-20))[goal>0].tolist())
            missed.append(int(((actual==0)&(target>0)).sum()))
            perhead.extend((actual[target>0]/target[target>0]).tolist())
            pred=answer(engine.ask(match_state))
            for j,ans in enumerate(pred):observations.append(branch(x,t,'nonself',a,j,ans))
            if a==0:
                trial=answer(engine.ask(raw))
                recorded=[z for z in old['obs']if z['arm']=='10'and z['r']==a]
                assert match(trial,recorded)
            del raw,match_state,identity
        put(dest,dict(obs=observations,mean=np.mean(motion),base=np.mean(before),frozen=np.mean(same),
                     missing=sum(missed),source_ratios=perhead,ratios=ratios))
        if (ix+1)%8==0:print(t,ix+1,round(time.monotonic()-stamp,1),flush=True)
    put('formal/strength_'+t+'.json',dict(code=digest(__file__),seconds=time.monotonic()-stamp))
if __name__=='__main__':
    with torch.no_grad():run(sys.argv[1])
