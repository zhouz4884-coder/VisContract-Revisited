"""Candidate selection on 12 declared teacher paths only."""
from pathlib import Path
import time,sys,math,itertools,torch,numpy as np
import core9 as c, c9math as cm, engine4 as e
def rank(q):return c.identity(['CS/R9/2026-12-28',q])
def neighbors(x,m,k,select=None):
    menu=m['menu'];w=m['width'];out=[]
    for ids in itertools.combinations(range(len(x)) if select is None else select,k):
        moves=[[a for a in menu[i]if a!=x[i]]for i in ids]
        for opts in itertools.product(*moves):
            if sum(w[i]*(sum(a)-sum(x[i]))for i,a in zip(ids,opts)):continue
            plan=x.copy()
            for i,b in zip(ids,opts):plan[i]=b
            out.append(plan)
    return sorted(out,key=rank)
def pool(m):
    x=m['anchor'];a=neighbors(x,m,1)+neighbors(x,m,2)
    small=[x]+sum([neighbors(x,m,k,[12,13,14])for k in (1,2,3)],[])
    if m['cap']==54:a+=small+neighbors(x,m,3)[:32]
    all0={c.identity(q):q for q in a if q!=x}
    return [x]+sorted(all0.values(),key=rank),small
def assess(layout,meta,pages):
    j=[menu.index(a) for menu,a in zip(meta['menu'],layout)];S=meta['S'];v={}
    for u in ('CC','CF','CC_first'):
        v[u]=np.mean([sum(p['U'][u][i][a]for i,a in enumerate(j))for p in pages])
    v['prior']=sum(r*(4.**-k+4.**-b)for r,(k,b) in zip(meta['prior_risk'],layout))
    for name in ('G','R_later','R_all'):
        v[name]=np.mean([sum(p['I'][name][i][a][j[S]]for i,a in enumerate(j)if i!=S)for p in pages])
    v['CG']=v['CC']+v['G'];v['CH']=v['CG']+v['R_later'];v['CH_all']=v['CG']+v['R_all']
    return {k:float(x)for k,x in v.items()}
def costs(pages):
    names=['anchor','vjp8_and_replay','center_columns','CC_single','H_grid','center_geometry','projection_setup','exact_geometry_and_controls','teacher_forced_and_generation']
    sets={'CH':names,'CG':[x for x in names if x not in ('vjp8_and_replay','H_grid','projection_setup')],
          'CC':['teacher_forced_and_generation','anchor','center_columns','CC_single'],'CF':['teacher_forced_and_generation','CF_single']}
    out={}
    for n,ks in sets.items():
        parts=[p['times'][k]for p in pages for k in ks]
        out[n]=dict(wall=sum(v['wall_s']for v in parts)+sum(p['capture_and_generate_s']for p in pages),
            gpu_span=sum(v['cuda_span_s']for v in parts),fwds=sum(v['calls']for v in parts),vjp=len(pages)*8 if n=='CH'else 0)
    return out
def static(cap,base):
    plans={'C0':c.anchors('B',cap)}
    for k,v in c.BASE['B'][str(cap)].items():plans['old_'+k]=v
    for k,v in c.read(base/'layouts.json').items():plans[k]=v
    if cap==54:
        plans.update(K2V1=[[2,1]]*15,K1V2=[[1,2]]*15)
        for k,v in c.read('Recal2/layouts.json').items():
            if k in plans:assert plans[k]==v
            else:plans[k]=v
    return plans
@torch.no_grad()
def collect(m):
    samples=[];start=c.cuda()
    for q in c.pages(m,'cal'):
        x,T=cm.teacher(q);zf=cm.forward(q,x,T)
        samples.append((q,x,T,zf))
    return samples,c.cuda()-start

def run_stage(dest,cap,m,data,prepare):
    folder=Path('Fit')/('c'+str(cap));meta=c.read(folder/'meta.json')
    ref=c.read('../R6/PriceFixB/env.json')
    meta['prior_risk']=ref['policy']['measures']['joint']
    pages=[c.read(folder/f'page{i:02d}.json')for i in range(12)]
    plans=static(cap,folder);cost=costs(pages)
    first,small=pool(meta);tail=set(c.identity(q)for q in small)
    for p in list(plans.values())+first:
        assert c.units(m.rule['price'],p)==cap
    dest.mkdir();name=c.identity
    t0=c.cuda();scores=[assess(q,meta,pages)for q in first]
    ranking_s=c.cuda()-t0
    c.write(dest/'pool.lock.json',dict(meta=meta,pool=first,proxy=scores,small=sorted(tail),static=plans,basis=cost,utc=time.time(),
         prepare_s=prepare,ranking_s=ranking_s))
    seen={};records=[]
    def visit(q,op):
        k=name(q)
        if k in seen:return seen[k]
        start_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
        t=c.cuda();start_event.record()
        losses=[cm.loss(z,cm.forward(p,x,T,q))for p,x,T,z in data]
        end_event.record();values=torch.stack(losses).tolist()
        r=dict(phase=op,elapsed=c.cuda()-t,gpu=(start_event.elapsed_time(end_event)/1000),
           layout=q,identity=k,index=len(records),loss=float(np.mean(values)),values=values,peak=torch.cuda.max_memory_allocated())
        c.write(dest/f"eval{len(records):04d}.json",r)
        records.append(r);seen[k]=r
        if len(records)%10==0:print(cap,op,len(records),round(r['loss'],5),round(r['elapsed'],3),flush=True)
        return r
    for q in first:visit(q,'initial')
    def best(items):return min(items,key=lambda r:(r['loss'],r['layout']))
    first_best=best(records)
    a=first_best['layout'];second=sorted(neighbors(a,meta,1)+neighbors(a,meta,2),key=rank)
    rest=[q for q in second if name(q)not in seen][:(48 if cap==54 else 16)]
    c.write(dest/'next.lock.json',dict(anchor=first_best['identity'],pool=rest,utc=time.time()))
    for q in rest:visit(q,'recenter')
    selected={'CS_best':best(records)['layout'],'CS_round1':a}
    if cap==54:selected['CS_small']=best([v for k,v in seen.items()if k in tail])['layout']
    curves={}
    for mode in ['seconds','calls','gpu']:
        counter=prepare if mode=='seconds'else 12 if mode=='calls'else 0.
        mult=cost['CH'][{'seconds':'wall','gpu':'gpu_span','calls':'fwds'}[mode]]
        for r in records:
            counter+=r[{'seconds':'elapsed','gpu':'gpu'}[mode]] if mode!='calls'else 12
            r['price_'+mode]=counter
        for frac in [0.25,.5,1.,2.]:
            sub=[r for r in records if r['price_'+mode]<=mult*frac]
            if sub:
                r=best(sub);selected[f'CS_{mode}_{frac}']=r['layout']
                curves[f'{mode}_{frac}']={'n':len(sub),'budget':mult*frac,'spent':sub[-1]['price_'+mode],'id':r['identity'],'loss':r['loss']}
    c.write(dest/'search.lock.json',dict(selected=selected,curves=curves,utc=time.time()))


    visit_list=len(records)
    for k in ('hash','prior','CF','CC','CG','CH','CH_all'):
        order=list(range(1,len(first)))
        if k!='hash':order.sort(key=lambda i:(scores[i][k],first[i]))
        ordered=[records[i]for i in [0]+order]
        for n in sorted(set([2,5,9,17]+[1+math.ceil(t*len(order))for t in (.1,.2,.5,1.)])):
            if n>len(ordered):continue
            r=best(ordered[:n]);label=f'guide_{k}_{n}'
            charge=cost['CH'if k.startswith('CH')else k]['wall'] if k not in ('hash','prior')else prepare
            nsel=[x for x in ordered[:n]if not(k in ('CC','CG','CH','CH_all')and sum(a!=b for a,b in zip(x['layout'],meta['anchor']))<=1)]
            curves[label]=dict(id=r['identity'],loss=r['loss'],n=n,net_evals=len(nsel),estimated_s=charge+sum(x['elapsed']for x in nsel))
            selected[label]=r['layout']
    for v in plans.values():visit(v,'postlock')
    for l,plan in plans.items():selected[l]=plan
    c.write(dest/'final.json',dict(first=len(first),recenter=len(rest),post=len(records)-visit_list,curves=curves,selected=selected,order=[z['identity']for z in records],
        actual={k:v['loss']for k,v in seen.items()},best=first_best['identity'],cost=cost))
    print('saved',cap,len(first),len(rest),len(seen),len({name(v)for v in selected.values()}),flush=True)
@torch.no_grad()
def run(job):
    d=Path(job);d.mkdir(exist_ok=False);m=e.Model('B')
    c.write(d/'env.json',dict(**c.stamp(m,__file__),math=c.digest('c9math.py'),protocol=c.digest('CS_plan.zh.md')))
    data,prepare=collect(m)
    for cap in [54,45]:
        run_stage(d/('c'+str(cap)),cap,m,data,prepare)
    print('completed',2)
if __name__=='__main__':run(*sys.argv[1:])
