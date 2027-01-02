"""Secondary anchor: 8 training questions, rendered on the same projected tables.
No synthetic query replaces the original. Score with exact answer text, include invalid predictions.
No anchor is a new independent fact."""
from forward17 import *
from render16 import _template
from support17 import inputs
from loader17 import load
from loader_L import load as third
import unicodedata,collections
def renderq(m,x,orders):
    o=render(m,x,orders)
    tokens=[]
    for j,y in enumerate(orders):
        intro,p,v,spans,qs=material(x,y)
        text=_template(m.proc,m.tag,intro+p+v+x['orig_question'])
        tt=m.proc.tokenizer.encode(text,add_special_tokens=False)
        assert tt[:o.n]==o.pre[j].tolist()
        tokens.append(tt[o.n:])
    assert all(t==tokens[0]for t in tokens)
    o.q=tokens[:1]
    return o
def assay(t,m,x):
    o=renderq(m,x,[read_order(x,k)for k in range(6)])
    w=renderq(m,x,[write_order(x,k)for k in range(6)])
    assert w.q==o.q and torch.equal(o.pre[:,o.v0:],w.pre[:,w.v0:])
    engine=Model(m)
    def ask(c):
        a=engine.generate(torch.tensor(o.q,device='cuda').repeat(6,1),c,24)
        return [s.strip() if k else None for s,k in zip(a['answers'],a['stopped'])]
    donor=engine.encode(w);dw=ask(donor)
    ref=engine.encode(o);rr=ask(ref)
    iso=ask(engine.encode(o,blocked=True))
    assert ask(transplant(ref,ref,sum(o.slots,[]))[0])==rr
    ans=[]
    for i in range(6):
        base=take(ref,[i]*6)
        a=sum(o.slots,[])
        joint=join(sub(base,slice(0,o.v0)),sub(donor,slice(o.v0,None)))
        replay=transplant(joint,base,a)[0]
        single=transplant(base,donor,a)[0]
        ans.append(dict(native=[rr[i]]*6,writer=dw,full=ask(joint),full_repair=ask(replay),digits=ask(single),isolated=[iso[i]]*6))
    return ans
def aggregate(blocks):
    totals={}
    for var in ['native','writer','full','full_repair','digits','isolated']:
        tally=collections.Counter()
        for x,res in blocks:
            e=x['orig_index'];assert 0<=e<3
            for i,j in product(range(6),repeat=2):
                truth=x['values'][e];wrong=x['values'][3+P[j][P[i].index(e)]]
                rr=res[i];a=rr[var][j]
                both=(rr['native'][j]==rr['writer'][j]==truth)
                tally.update(n=1,correct=int(a==truth),stopped=int(a is not None),
                        both=int(both),both_to_pred=int(both and a==wrong),pred=int(a==wrong),
                        other_competing=int(a in x['values'][3:] and a!=wrong),
                        repaired_after_break=int(both and rr['full'][j]==wrong and a==truth))
        totals[var]=dict(tally)
    return totals
if __name__=='__main__':
    t=sys.argv[1]
    checks=[x for x in inputs('natural') if 'orig_question' in x and x['orig_question']]
    assert len(checks)==8
    model=(third if t=='L' else load)(t)
    stamp=time.monotonic()
    out=[]
    with torch.no_grad():
        for j,x in enumerate(checks):
            file=Path('private/original_'+t)/(x['pid']+'.json')
            if not file.exists():put(file,assay(t,model,x))
            out.append((x,rd(file)))
            print(t,len(out),round(time.monotonic()-stamp,1),flush=True)
    put('formal/anchor_'+t+'.json',dict(result=aggregate(out),seconds=time.monotonic()-stamp,panel_count=8,sha=digest(__file__)))
