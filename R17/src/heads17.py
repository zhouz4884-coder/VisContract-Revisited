from readops import *
e=Model(model)
meta=[]
for n,line in enumerate(Path('input/cal_facts.jsonl').read_text().splitlines()):
    t=time.monotonic();x=derive(json.loads(line),'letter')
    o=render(model,x,[read_order(x,r)for r in range(6)])
    p=render(model,x,[write_order(x,r)for r in range(6)],'w')
    assert o.q==p.q and torch.equal(o.pre[:,o.v0:],p.pre[:,p.v0:])
    dst=e.encode(p);src=e.encode(o);cap={}
    a,_=e.ask(src,capture(o,'all',cap))
    b,_=e.ask(dst)
    assert sorted(cap)==list(range(len(model.lm.layers)))
    scores=choose(e,o,src,dst,cap)
    hit=lambda y:sum(sum(v.strip()==x['values'][i] and t for i,(v,t) in enumerate(zip(y1['answers'],y1['stopped'])))for y1 in y)
    meta.append(dict(pid=x['pid'],r=hit(a),w=hit(b),scores=scores))
    print(n,model.tag,'ok',round(time.monotonic()-t,2),flush=True)
x=np.array([entry['scores']for entry in meta]).mean(0)
n=max(1,x.shape[1]//4)
scores=x[:,:,2]
pick=np.argsort(-scores,axis=-1,kind='stable')
layer=int(np.argmax(np.take_along_axis(scores,pick[:,:n],1).mean(1)))
heads=pick[layer,:n].tolist()
controls=[]
for i in heads:
    controls.append(min((j for j in range(scores.shape[1])if j not in heads+controls),
            key=lambda j:abs(x[layer,j,1]-x[layer,i,1])))
result=dict(layer=layer,heads=heads,control=controls,means=x.tolist(),r=sum(m['r']for m in meta),w=sum(m['w']for m in meta),n=len(meta)*18,denominator=len(meta))
put('runtime/cal_'+model.tag+'.json',result)
print('locked selection',model.tag,layer,heads,controls,result['r'],result['w'],result['n'])
