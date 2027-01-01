"""Usage: python -B report.py local.json aggregate.json
Only aggregate results are for release. Outputs concern the first answer token.
"""
from pathlib import Path
import json,sys,hashlib
from collections import Counter
import numpy as np
from worlds import perm,pairs,groups,forecast,comp
assert __debug__
raw=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
for name,digest in raw['meta']['source'].items():
    body=(Path(__file__).parent/name).read_bytes()
    assert digest in (hashlib.sha256(body).hexdigest(),hashlib.sha256(body.replace(b'\r\n',b'\n')).hexdigest())
arms=raw['arms']
only=raw['isolated']
assert all(len(a)==576 for a in arms.values())
truth={x:{'P':perm[x[0]][0],'V':perm[x[1]][perm[x[0]][0]],'F':perm[x[1]][perm[x[0]][0]]}for x in pairs}
def z(x):return np.array(arms['F'][x[0]*24+x[1]]['values'],np.float64)
def switch4():
    unique=set()
    for pi,vi in pairs:
        p,v=perm[pi],perm[vi]
        i=p[0]
        for j in set(v)-{i}:
            s=list(range(4))
            s[i],s[j]=s[j],s[i]
            a=perm.index(comp(s,p));b=perm.index(comp(v,s))
            four=[(pi,vi),(pi,b),(a,vi),(a,b)]
            h=tuple(sorted(four))
            if h in unique:continue
            unique.add(h)
            assert [truth[x]['F']for x in four]==[v[i],v[j],v[j],v[i]]
            m=[z(x)[v[i]]-z(x)[v[j]]for x in four]
            yield four,(m[0]-m[1]-m[2]+m[3])/4
    assert len(unique)==432
def evaluate(candidate):
    def answer(rec):return rec['idx'] if candidate or rec['valid'] else None
    def pred(x,k):return answer(arms[k][24*x[0]+x[1]])
    def ok(x,k):return pred(x,k)==truth[x][k]
    def both(x):return ok(x,'P') and ok(x,'V')
    def triads(filt):
        pairs1=Counter();steps=Counter()
        anchors=0
        for x,y,w in groups():
            a=pred(x,'F')
            if ok(x,'F')or a==None or (filt and not both(x)):continue
            anchors+=1
            def guess(g,t):
                return next((k for k,v in g.items() if v==pred(t,'F')),'out')
            seq=[guess(g,t)for g,t in zip(forecast(x,a),(y,w))]
            steps.update(seq)
            pairs1[seq[0] if seq[0]==seq[1]else 'mixed']+=1
        return dict(eligible=anchors,two_directions=dict(pairs1),all_steps=dict(steps))
    events=Counter(''.join('1'if ok(x,k)else'0'for k in ('P','V','F'))for x in pairs)
    passed=sum(both(x)for x in pairs)
    counts={k:sum(ok(x,k)for x in pairs)for k in arms}
    # Compute the exact accuracy of the independent pipeline, with invalid items counted as failures.
    C=np.zeros((4,4),int);D=np.zeros((4,4),int)
    for i,p in enumerate(perm):
        k=answer(only['P'][i])
        if k!=None:C[p[0],k]+=1
        for j in range(4):
            w=answer(only['V'+str(j)][i])
            if w!=None:D[p.index(w),j]+=1
    def serial(x):
        i,j=x
        h=answer(only['P'][i])
        return None if h==None else answer(only['V'+str(h)][j])
    good=both_right=via_wrong=lost=0
    for x in pairs:
        if serial(x)==truth[x]['F']:
            good+=1
            both_right+=int(ok(x,'F'))
            via_wrong+=int(answer(only['P'][x[0]])!=truth[x]['P'])
        else:lost+=int(ok(x,'F'))
    assert good==int((C*D).sum())
    missing=[sum(answer(only[which][x[col]])==truth[x]['F']for x in pairs)for col,which in enumerate(['F_onlyP','F'])]
    assert max(missing)<=144
    sq=Counter()
    for quad,delta in switch4():
        n=sum(ok(x,'F') for x in quad)
        complete=all(both(x)for x in quad)
        sq['all']+=1
        sq['P_V_all']+=complete
        sq['P_V_all_F_not_all']+=complete and n!=4
        sq['F_all']+=n==4
        sq['P_V_F_all']+=complete and n==4
        if n==4:assert delta>=0
    return dict(correct=counts,patterns_PVF=dict(sorted(events.items())),both_subquestions=passed,
        both_correct_F_wrong=events['110'],union_lower_bound=max(0,counts['P']+counts['V']-576-counts['F']),
        single_source_F_correct=missing,
        serial=dict(C_count_over_6=C.tolist(),D_count_over_24=D.tolist(),correct=good,
            correct_via_wrong_box=via_wrong,correct_only_serial=good-both_right,correct_only_direct=lost),
        op_triples=triads(False),component_pass_triples=triads(True),squares=dict(sq))
def factorial():
    Z=np.stack([z(x)for x in pairs]).reshape(24,24,4)
    y=np.array([truth[x]['F']for x in pairs]).reshape(24,24)
    t=np.eye(4)[y]-.25
    assert (t.sum(0)==0).all()and(t.sum(1)==0).all()
    Z=Z-Z.mean(2,keepdims=True)
    additive=Z.mean(0,keepdims=True)+Z.mean(1,keepdims=True)-Z.mean((0,1),keepdims=True)
    inter=Z-additive
    margin=lambda s:float((s*t).sum(-1).mean()*4/3)
    assert abs(margin(additive))<1e-9 and abs(margin(Z)-margin(inter))<1e-9
    a=additive.argmax(-1)==y
    b=Z.argmax(-1)==y
    cells=list(switch4())
    cuts=np.array([q for _,q in cells])
    assert abs(cuts.mean()-margin(Z))<1e-9
    return dict(mean_target_margin=margin(Z),additive_margin=margin(additive),
        mixed_margin=margin(inter),square_mean=cuts.mean(),square_positive=int((cuts>0).sum()),
        square_negative=int((cuts<0).sum()),strict_four=int(sum(all(z(x)[truth[x]['F']]>np.delete(z(x),truth[x]['F']).max()for x in quad) for quad,_ in cells)),
        additive_hit=int(a.sum()),full_hit=int(b.sum()),fixed=int((~a & b).sum()),broken=int((a & ~b).sum()))
report=dict(meta=raw['meta'],whole_vocab=evaluate(False),four_choices=evaluate(True),decomposition=factorial(),
    formats={k:dict(valid=sum(r['valid'] for r in arm),top_ties=sum(r['tie']for r in arm),
        candidate_ties=sum(r['choice_tie'] for r in arm))for k,arm in arms.items()})
assert report['four_choices']['correct']['F']==report['decomposition']['full_hit']
with Path(sys.argv[2]).open('x',encoding='utf8',newline='\n')as f:
    print(json.dumps(report,indent=2,allow_nan=False),file=f)
