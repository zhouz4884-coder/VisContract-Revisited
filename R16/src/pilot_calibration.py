from adapter16 import *
from render16 import render,route
from collections import defaultdict
data=defaultdict(list)
for line in Path('input/cal_inputs.jsonl').read_text().splitlines():
 x=json.loads(line);data[x['parent'],x['vocab']].append(x)
eng=Engine(model)
ss={}
for bx,parent in enumerate(sorted(set(p for p,v in data))[:job.get('limit',1)]):
 for vocab in ['number','letter']:
    items=route(data[parent,vocab]);t=time.time()
    o=render(model.proc,model.tag,items,'text')
    eng.set(o,items)
    n=eng.prefix();ck=eng.ask(n)
    z,final=eng.end(ck,'all')
    rec=eng.records
    sc=[];row=[];digit=[]
    for j,v in rec.items():
        a,b,c=cal(v['L'],v['W'],o['ids']);sc.append(a);row.append(b);digit.append(c)
    scores=torch.stack(sc)
    assert torch.stack([v['good']for v in rec.values()]).all()
    print('cal',bx,vocab,round(time.time()-t,3),scores.argmax().item(),scores.max().item(),flush=True)
    ss.setdefault(vocab,[]).append((scores,row,digit))
    if bx==0:
        eng.sel=int(scores.argmax())
        p=eng.decode(z,final)
        z0,final0=eng.end(ck)
        assert torch.equal(z,z0) and diff(final,final0)==0
        z1,final1=eng.end(ck,eng.sel,grad=True)
        assert torch.equal(z,z1) and diff(final,final1)==0
        a=eng.records[eng.sel]
        ds,info=edits(a['L'],a['W'],a['V'],eng.fr,eng.fq,eng.ids,row=row[eng.sel],digit=digit[eng.sel],Q=a['Q'],K=a['K'],scale=a['scale'],donor=eng.mirror,w32=a['W32'])
        print('diag',{k:v.max().item()for k,v in info.items() if 'err'in k or k in ('invalid','native_excess')},'grad',eng.gradient.norm().item(),list(ds))
        print('cache',len(n),len(final1),'answers',sum(sum(r['stopped'])for r in p),'shape',o['prefix'].shape,model.eos)
        w=eng.prefix('W0')
        assert diff(w,take(w,[2,3,0,1]),slice(o['v'][0],None))==0
        c=eng.ask(w,'R0');z,_=eng.end(c)
        assert torch.equal(z[:8],z[8:])
        print('zero-ok',time.time()-t,torch.cuda.max_memory_allocated())
if job.get('limit')==24:
    scores0=torch.stack([r[0] for group in ss.values()for r in group])
    mean=scores0.mean(0)
    sel=mean.argmax().item()
    t=dict(sel=sel,scores=mean.cpu().tolist(),all=scores0.cpu().tolist())
    for vocab,recs in ss.items():
        t[vocab]=[torch.stack([r[j][sel]for r in recs]).mean(0).cpu().tolist()for j in [1,2]]
    print('cal-selected',sel,mean[sel].item())
    with open('runtime/cal_'+model.tag+'_'+job['ver']+'.json','x')as f:json.dump(t,f)
