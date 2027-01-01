"""Post hoc numerical-path audit on the same preselected 48 DEV parents.
Replay the suffix at native precision and with a float32 suffix only. No label file needed.
All forecasts come from the original locked records. No refitting, no rewriting scores.
"""
from run16 import *
from loader import load as orig
from loader_L import load as llama
from torch.func import functional_call
def convert(x,hp):
    if not hp:return x
    if torch.is_tensor(x):return x.float() if x.is_floating_point()else x
    if isinstance(x,tuple):return tuple(convert(z,hp)for z in x)
    if isinstance(x,dict)or hasattr(x,'items'):return {k:convert(v,hp)for k,v in x.items()}
    return x
def calc(m,e,ck,z,states,smallft,delta,mode):
    is32=mode!='orig';dt=torch.float if is32 else torch.bfloat16
    ref=e.post
    if mode=='rounded':h_in=(ref.float()+delta).bfloat16().float()
    elif mode=='orig':h_in=(ref.float()+delta).bfloat16()
    else:h_in=ref.float()+delta
    kv=state(convert(tuple(ck),is32))
    def post(mod,args,out):return h_in
    handle=m.lm.layers[e.sel].self_attn.o_proj.register_forward_hook(post)
    h=None
    try:
        for j in range(e.sel,len(m.lm.layers)):
            mod=m.lm.layers[j];args,kw=states[j]
            kw=kw.copy();kw.pop('past_key_values',None)
            kw=convert(kw,is32);kw['past_key_values']=kv
            args=convert(args,is32)
            if args:
                a=(h if h is not None else args[0],)+args[1:]
            else:
                if h is not None:kw['hidden_states']=h
                a=()
            if is32:
                params={k:p.float()for k,p in mod.named_parameters()}
                out=functional_call(mod,params,a,kw)
            else:out=mod(*a,**kw)
            h=out[0]if isinstance(out,tuple)else out
        if not is32:
            return e.score(m.lm.norm(h))[:,e.cand]
        h=functional_call(m.lm.norm,{k:p.float()for k,p in m.lm.norm.named_parameters()},(h,))
        out=F.linear(h[:,-1],smallft)
        return torch.tanh(out/e.cap)*e.cap if e.cap else out
    finally:handle.remove()
def main(t):
    m=(llama if t=='L'else orig)(t)
    d=Path('out/formal_'+t+'/dev_text')
    dest=Path('private/precision_'+t);dest.mkdir(exist_ok=True)
    pred={r['id']:r for r in map(json.loads,(d/'predictions.lock.jsonl').open())}
    assert sha(d/'predictions.lock.jsonl')==read(d/'before.json')['pred']
    e=Engine(m);e.sel,tbl=setup(t)
    data=panels('dev');deep=layerset(data);stamp=time.time()
    for it,k in enumerate([key for key in data if key[0]in deep]):
        file=dest/('_'.join(k)+'.json')
        if file.exists():continue
        items=data[k];o=render(m.proc,t,items,'text');e.set(o,items)
        e.offsets=tbl[k[1]]
        ref=read(d/'main'/file.name)
        n=e.prefix()
        ck=e.ask(n)
        states={};handles=[]
        def pre(j):
            def f(mod,aa,kw):states[j]=(aa,kw.copy())
            return f
        for j in range(e.sel,len(m.lm.layers)):
            handles.append(m.lm.layers[j].register_forward_pre_hook(pre(j),with_kwargs=True))
        try:e.z,st=e.end(ck,e.sel,delta=torch.zeros((16,1,m.cfg.hidden_size),device='cuda'))
        finally:
            for handle in handles:handle.remove()
        ds,info,_=projections(e,False)
        small=m.net.lm_head.weight[e.cand].float()
        result={}
        for mode in ['orig','fp32','rounded']:
            rows={}
            for a in ('N','A','G'):
                z=calc(m,e,ck,e.z,states,small,ds[a].reshape(16,1,-1),mode)
                z=z.reshape(4,4,4)
                if mode=='orig':
                    saved=[s['scores']for s in ref['obs']if s['arm']==a]
                    err=float((z-z.new_tensor(saved)).abs().max())
                    assert err==0,(it,k,err,a)
                ix=e.ids[0,e.fr]
                f=z[:,e.fq,:][:,:,ix].double()
                rows[a]=(f[...,0]-f[...,1]).cpu().numpy()
            result[mode]={a:v.tolist()for a,v in rows.items()}
        if it%8==0:print(t,it,round(time.time()-stamp),torch.cuda.max_memory_allocated(),flush=True)
        write(file,dict(data=result,ids=[x['id']for x in items]))
    from _stat_core import infer
    strata=subsets(data);names=sorted(deep)
    group=[next(k for k,v in strata.items()if p in v) for p in names]
    targets=defaultdict(list)
    for p in names:
        cells=[read(dest/(p+'_'+v+'.json'))for v in ('number','letter')]
        forecasts=[pred[i]['pred']for x in cells for i in x['ids']]
        def change(g,a):
            u=np.array(g)-np.array(a)
            return (u[:,0]-u[:,1])/2
        dp={k:change([row[k]['G']for row in forecasts],[row[k]['A']for row in forecasts])for k in ('vjp','actual_vjp','shuffle','random')}
        def add(k,v):targets[k].append(float(np.mean(v)))
        for mode in ('orig','fp32','rounded'):
            vals={a:sum((x['data'][mode][a]for x in cells),[])for a in ('A','G')}
            u=change(vals['G'],vals['A'])
            add(mode+'_zero',abs(u));add(mode+'_unchanged',u==0)
            for k,forecast in dp.items():
                add(mode+'_'+k,abs(u-forecast))
                add(mode+'_gain_'+k,abs(u)-abs(u-forecast))
                add(mode+'_rightsign_'+k,u*forecast>0)
    summary=infer(targets,group,family=(),units_logit=targets)
    write(Path('formal')/('precision_'+t+'.json'),dict(source=sha(__file__),tag=t,n=48,time=time.time()-stamp,
        note='Secondary sensitivity check: original predictions vs change in two-candidate d under suffix arithmetic, no generation or fitting.',endpoints=summary))
    for k in ('orig_gain_vjp','fp32_gain_vjp','rounded_gain_actual_vjp'):print(t,k,summary[k]['mean'],flush=True)
if __name__=='__main__':
    with torch.no_grad():main(sys.argv[1])
