"""CPU-only, synthetic tensors. Imports no model or held-out predictions. Run with python -B check_position.py."""
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import torch
import ast, os, hashlib, json, math, struct, sys
import numpy as np

HERE=Path(__file__).resolve().parent
R7=HERE.parents[1];R6=R7.parent/'R6'
sys.path[:0]=[str(R7),str(R6)]
import position_plan as plan
from prior import key_id
DT=torch.bfloat16
torch.set_num_threads(1)
torch.manual_seed(1712)
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=load(R7/'physical_lock.json')
for name,expected in lock.items():
    assert sha(R7/name)==expected,name

def cpu_defs(path,names,g):
    """Extract named local definitions. Replace only CUDA allocations by CPU tensors."""
    txt=path.read_text(encoding='utf8').replace("device='cuda'","device='cpu'").replace('.cuda()', '.cpu()')
    tree=ast.parse(txt)
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert {n.name for n in tree.body}==set(names)
    exec(compile(tree,str(path),'exec'),g)
    return SimpleNamespace(**{n:g[n]for n in names})
def attention(layer,q,k,v,mask,**kw):
    assert kw['is_causal'] is False
    groups=q.size(1)//k.size(1)
    K=k.repeat_interleave(groups,dim=1).double()
    V=v.repeat_interleave(groups,dim=1).double()
    y=(kw['scaling']*(q.double()@K.transpose(-1,-2))+mask.double()).softmax(dim=-1)
    return y@V
engine=cpu_defs(R6/'engine4.py',('Prefix','Read'),dict(globals()))
globals().update(Read=engine.Read,Prefix=engine.Prefix,ORIG=attention)
vis=cpu_defs(R7/'visual.py',('orders','pairlayout','policies','chosen','Mask'),dict(globals(),e=SimpleNamespace(DT=DT)))
ph=cpu_defs(R7/'physical.py',('policy','encode','parse','Archive'),dict(globals(),pp=plan,v=vis,solve=plan.solve))
def fake(tag,r,N,seed):
    src=hashlib.sha256((tag+'synthetic'+str(seed)).encode()).hexdigest()
    s=6 if tag in 'NM' else 5
    modules=[object() for j in range(r['n'])]
    model=SimpleNamespace(rule=r,L=r['n'],layers={id(u):i for i,u in enumerate(modules)})
    p=SimpleNamespace(src=src,end=N+s,start=N+s,position_rank=2,n=N,m=math.ceil(N/16),idx=torch.arange(s,s+N),model=model,blocks=[])
    for j,owner in enumerate(r['owner']):
        if owner<j:p.blocks.append(p.blocks[owner]);continue
        H=r['heads'];d=r['price'][j]//(4*H)
        # Post-rotation synthetic K is copied as-is. RMS-normalized V approximates Gemma value geometry.
        k=torch.randn(1,H,N+s,d)
        v=torch.randn_like(k)
        v=v/v.square().mean(-1,keepdim=True).sqrt()
        p.blocks.append((k.to(DT),v.to(DT)))
    return p,modules,torch.randn(N,96,dtype=DT).float()

def test_tensor(tag,r,measures,N):
    p,mods,x=fake(tag,r,N,100)
    order=vis.orders(p,x,full=True)
    assert vis.orders(p,x,full=False)=={k:order[k] for k in ('div','det')}
    z,opts=ph.policy(r,measures,N,p.m)
    assert len(opts)==13 and opts['div_last']==('div','last',0) and opts['div_flat']==('div','flat',0)
    packets={};memo={};items=[];s=p.end-N
    for name,op in opts.items():
        blob,cost=ph.encode(p,z,order,op,memo)
        parsed=ph.parse(p.model,blob)
        assert parsed[2]==op[2] and parsed[0]==(N,s,N+s,2)
        packets[name]=len(blob);items.append(parsed)
        for j,(k,v) in enumerate(parsed[1]):
            pos=vis.chosen(p.src,N,j,op[0],order,z[op[1]][j])
            idx=torch.tensor(np.r_[np.arange(s),s+np.sort(pos)])
            assert torch.equal(p.blocks[j][0].index_select(2,idx),k)
            assert torch.equal(p.blocks[j][1].index_select(2,idx),v)
        assert len(blob)-cost==4*(10+r['n']+3*len(r['price']))+sum(r['price'])*s
    assert packets['div_swap']==packets['div_intact']
    assert len({sz for n,sz in packets.items() if n not in ('div_swap','div_intact')})==1
    errors=[];samples=0
    for names in [list(opts),['div_flat'],['div_last']]:
        small={k:opts[k] for k in names}
        reference=vis.Mask(p,z,small,order)
        pack=ph.Archive(p.model,[items[list(opts).index(k)]for k in names],torch.tensor([[1,2]]))
        for T,hist in [(2,0),(1,2)]:
            for u in (reference,pack):u.seen=[];u.history=hist
            for layer,mod in enumerate(mods):
                keys=p.blocks[layer][0];H=keys.size(1);D=keys.size(-1)
                q=torch.randn(len(names),H*2,T,D,dtype=DT)
                k=torch.randn(len(names),H,T+hist,D,dtype=DT)
                v=torch.randn_like(k)
                a=reference(mod,q,k,v,scaling=D**(-.5))
                b=pack(mod,q,k,v,scaling=D**(-.5))
                errors.append((a-b).abs().max().item());samples+=len(names)
    assert max(errors)<1e-10
    return dict(N=N,shape_header_bytes=4*(10+r['n']+3*len(r['price'])),prefix=s,bytes=packets['div_last'],
                bytes_swap=packets['div_swap'],max_f64_gap=max(errors),layer_arms=samples,n_files=len(items))

def layouts(tag,rule,cal,shapes):
    G=rule['sources']['global'];P=np.array(rule['price'])
    rows=[]
    for N in sorted(shapes):
        m=(N+15)//16;U=(N+4)//5
        z,opts=ph.policy(rule,cal,N,m)
        assert all(len(u)==len(P)and min(u)>=m and max(u)<=N for u in z.values())
        for k,q in z.items():
            if k not in ('intact','swap'):assert np.dot(P,q)==P.sum()*U
        assert np.dot(P,z['intact'])==np.dot(P,z['swap'])
        assert max(z['last'])==max(z['prev'])==N
        assert sorted(z['last'])==sorted(z['prev'])
        # The last vs previous full comparison only exchanges the last two global owners.
        un=z['last'].copy();un[G[-2]],un[G[-1]]=un[G[-1]],un[G[-2]]
        assert un==z['prev']
        C=lambda x:(np.arange(N)[None,:]<np.array(x)[:,None]).astype(int)
        assert np.array_equal(C(z['last']).sum(0),C(z['prev']).sum(0))
        assert np.array_equal(P@C(z['last']),P@C(z['prev']))
        assert all(z['flat'][k]==U for k in range(len(P)))
        fan=np.bincount(rule['owner']);budget=int(U*P.sum())
        rows.append(dict(N=N,u=U,m=m,groups={k:[z[k][i] for i in G] for k in ('last','prev','back','equal')},
                         row_cost=budget,coverage={k:max(z[k])/N for k in ('flat','last','prev','back','equal','cal')},
                         logical_reads={k:int(fan@z[k]) for k in ('last','prev','flat','back','equal','cal')}))
    return rows
def bias():
    rng=np.random.default_rng(8928)
    info=[]
    for seed in range(20):
        n=256
        x=rng.normal(size=(n,48))
        U=plan.unitgram(x);chosen=plan.logdet(U)
        full=plan.logdet(U,block=1,pool=n)
        flipped=plan.logdet(U[::-1,::-1])
        # Same embeddings, inverse row order for tie breaking only, then map back to original coordinates.
        reverse=[n-i-1 for i in flipped]
        assert max(chosen[:16])<=63 and min(reverse[:16])>=192
        S=set(chosen[:16])
        info.append([len(S&set(reverse[:16])),sum(i<=63 for i in full[:16]),
                     len(S&set(full[:16])),sum(i<=63 for i in chosen[:52])])
    return dict(n=256,seeds=len(info),first16_from_first64=16,mean_common_with_reverse=np.mean(info,axis=0)[0],
                mean_first64_in_fullpool=np.mean(info,axis=0)[1],mean_overlap_with_fullpool=np.mean(info,axis=0)[2],
                mean_first64_in_prefix52=np.mean(info,axis=0)[3])
def rms_probe():
    # Illustrative one-head test with known pre-normalization energy signal.
    gen=torch.Generator().manual_seed(487)
    out=[]
    for _ in range(20):
        x=torch.randn(256,256,generator=gen)
        x=x*torch.linspace(.2,2.,256).view(-1,1)
        y=x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
        a=y.square().sum(1).numpy()
        b=y.bfloat16().float().square().sum(1).numpy()
        high=lambda z:set(np.argsort(-z,kind='stable')[:16])
        low=lambda z:set(np.flatnonzero(z<np.quantile(z,.10)))
        out.append([a.std()/a.mean(),b.std()/b.mean(),len(high(a)&high(b)),len(low(a)&low(b))])
    return dict(zip(['cv_f32','cv_bf16','overlap16','overlap_bottom_decile'],map(float,np.mean(out,axis=0))))
def main():
    plan.check()
    results={'lock_sha':sha(R7/'physical_lock.json'),'cosine_bias':bias(),'rms_probe':rms_probe(),'checks':{}}
    for tag in 'NMBE':
        price=load(R6/'results'/('Price'+('Fix' if tag=='B' else '')+tag+'.json'))
        r=price['env']['prior'];cal=price['env']['policy']['measures']
        # Use only old model configurations, locked external calibration and sizes.
        shapes={v['inputs']['n'] for v in price['items']}
        charges=layouts(tag,r,cal,shapes)
        one=test_tensor(tag,r,cal,256 if tag in 'NM' else 266)
        print(tag,one,flush=True)
        results['checks'][tag]=dict(charges=charges,synth=one)
    b=json.dumps(results,indent=2,allow_nan=False)+'\n'
    (HERE/'checks.json').write_text(b,encoding='utf8')
    print(results['cosine_bias'])
if __name__=='__main__':main()

