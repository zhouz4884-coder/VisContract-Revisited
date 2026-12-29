"""Exact conditional transfer of R8 risk. Does not inspect R9 question labels."""
from pathlib import Path
import itertools
import core9 as c
def solve(v,width,global_ids,cap,side,step=2):
    actions=list(itertools.product(range(1,6),repeat=2))
    state={0:(0.,())}
    for i,w in enumerate(width):
        d={}
        for j,(k,b)in enumerate(actions):
            if i in global_ids and ((side=='k'and k<step)or(side=='v'and b<step)):continue
            for t,(loss,a)in state.items():
                use=t+w*(k+b)
                if use>cap:continue
                d[use]=min(d.get(use,(float('inf'),())),(loss+v[i][j],a+((k,b),)))
        state=d
    return list(map(list,state[cap][1]))
def main():
    data={}
    for tag in 'BENM':
        r=c.read('../R8/results/Low'+tag+'.json')['env']
        v=r['fit']['risks']['joint_rate']
        rule=c.read('../R6/results/Price'+('Fix'if tag=='B'else '')+tag+'.json')['env']['prior']
        width=[x//min(rule['price'])for x in rule['price']];G=rule['sources']['global']
        data[tag]={}
        for num in [2.5,3.]:
            cap=int(num*sum(width));plans={}
            a=c.anchors(tag,cap)
            assert solve(v,width,G,cap,'none')==a
            for side in ['k','v']:
                plans['floor_'+side]=solve(v,width,G,cap,side)
            # Exact swap controls. Start at k-floor; flip one 2/1 global source to 1/2.
            K=plans['floor_k']
            for i in G:
                if K[i]==[2,1]:
                    z=K.copy();z[i]=[1,2];plans['flip_'+str(i)]=z
            # Independently choose one local 1/1 recipient next to first global of the same total width.
            # Swap the available pair of one-bit increments between 2/1 and 1/2 on the local sources.
            choices=[i for i,x in enumerate(K)if x==[2,1]and i in G]
            if choices:
                i=choices[0];ids=[j for j in range(i-1,-1,-1)if j not in G and K[j]==[1,1]and width[j]==1][:width[i]]
                assert len(ids)==width[i]
                for t in ['k','v']:
                    z=K.copy();z[i]=[1,1]
                    for j in ids:z[j]=[2,1]if t=='k'else[1,2]
                    plans['loc_'+t]=z
            for x in plans.values():assert c.units(width,x)==cap
            data[tag][str(cap)]=plans
            print(tag,cap,' '.join(str(i)+':'+str(k)+str(b)for i,(k,b)in enumerate(K)if k+b>2),list(plans)[2:])
    c.write('floors.json',data)
if __name__=='__main__':main()