"""Run with python -B c9test.py. CPU-only synthetic controls, never loads model data."""
import sys
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json
import math
from types import SimpleNamespace
from unittest.mock import patch
import itertools
import torch
import numpy as np
import c9math as cm
import c9fit as fit
import c9dp as dp


def dptest():
    rng=np.random.default_rng(1081)
    count=0
    for n in range(2,6):
        for S in range(n):
            menu=[[(1,1),(1,2),(2,1),(2,2)][:rng.integers(2,5)] for _ in range(n)]
            w=rng.integers(1,4,size=n).tolist()
            ix=list(itertools.product(*[range(len(x)) for x in menu]))
            cost=[sum(w[j]*sum(menu[j][s]) for j,s in enumerate(r)) for r in ix]
            U=[rng.integers(-2,3,size=(5,len(x))) for x in menu]
            edge=[None if i==S else rng.integers(-2,3,size=(5,len(x),len(menu[S]))) for i,x in enumerate(menu)]
            for cap in sorted(set(cost))[::2]:
                seq=[a for a,b in zip(ix,cost) if b==cap]
                for I in (None,edge):
                    val,act=dp.solve_many(w,cap,menu,U,S,I)
                    for r in range(5):
                        def score(x):
                            return sum(U[i][r,s]+(I[i][r,s,x[S]] if I is not None and i!=S else 0)
                                       for i,s in enumerate(x))
                        v,lo=min((score(x),x) for x in seq)
                        assert v==val[r] and lo==tuple(act[r])
                        count+=1
    try:dp.solve([1],1,[[(1,1)]],[[0]],0)
    except ValueError:pass
    else:raise AssertionError('Bad cap accepted')
    print('signed exact and lexicographic DP cases:',count)


def geometry():
    p=torch.tensor([[.98,.01,.01]],dtype=torch.double)
    x=p.new_tensor([[0,1,-1]])
    W=cm.bucket(p,1)
    assert cm.project(W,x).square().sum()==0 and abs(cm.fisher(p,x,x)-.01)<1e-14
    for t in range(1,5):
        f=torch.randn(t,19,dtype=torch.double)
        c=f+torch.randn_like(f)*.5
        p=f.softmax(-1)
        p[0,0:3]=p[0].max()
        p=p/p.sum(-1,keepdim=True)
        for budget in (8,12,18*t):
            W,meta=cm.bucket(p,budget,True)
            assert meta[0]['top'][0]==0
            assert W.sum(-1).abs().max()<1e-12
            assert ((W.abs().sum(-1)>0).sum(-1)==1).all()
            for j in range(5):
                a,b=torch.randn_like(f),torch.randn_like(f)
                shift=torch.arange(t,dtype=f.dtype)[:,None]+5.
                assert abs(cm.loss(f+shift,a-shift)-cm.loss(f,a))<3e-14
                assert torch.allclose(cm.project(W,a+shift),cm.project(W,a),atol=2e-14,rtol=0)
                assert abs(cm.fisher(p,a+shift,b-shift)-cm.fisher(p,a,b))<3e-14
                loss=0.
                for i,v in enumerate(meta):
                    mask=torch.ones(19,dtype=torch.bool);mask[v['top']]=False
                    pp=p[i,mask]
                    aa,bb=a[i,mask],b[i,mask]
                    loss+=((pp*aa*bb).sum()-(pp*aa).sum()*(pp*bb).sum()/pp.sum())/(2*t)
                assert abs(cm.fisher(p,a,b)-cm.project(W,a)@cm.project(W,b)-loss)<3e-14
        v,u=c+torch.randn(4,t,19),c+torch.randn(3,t,19)
        g=fit.kl_edges(c,u,v)
        for i,j in itertools.product(range(3),range(4)):
            kl=lambda x:cm.loss(f,x,True)
            expect=kl(u[i]+v[j]-c)-kl(u[i])-kl(v[j])+kl(c)
            assert torch.allclose(g[i,j],expect,rtol=1e-11,atol=1e-13)
        pw=cm.random_rows(p,1)
        assert torch.equal(pw,cm.random_rows(p,1)) and not torch.equal(pw,cm.random_rows(p,2))
    print('Householder, exact tail covariance, tie order, KL and seeds passed')


class ToyRead:
    """Single-sequence differentiable stub with GQA and repeated KV. Not a GPU replay."""
    def __init__(self,p,arms,comp):
        self.p=p
    def __call__(self,mod,q,k,v,mask=None,**kw):
        i=self.p.model.layers[id(mod)]
        pk,pv=self.p.blocks[i]
        L=k.size(2)
        mask=k.new_zeros(L,L+pk.size(2))
        mask[:,-L:]=k.new_full((L,L),-torch.inf).triu_(1)
        m=torch.nn.functional.scaled_dot_product_attention(
            q,torch.cat((pk,k),2).repeat_interleave(2,1),
            torch.cat((pv,v),2).repeat_interleave(2,1),mask,scale=kw['scaling'])
        return m.transpose(1,2).contiguous(),None
    def forward(self,x,last):
        self.history=0
        m=self.p.model
        state=m.emb[x]
        shared={}
        for i,mod in enumerate(m.mods):
            q=(state@m.wq[i]).view(1,-1,4,8).transpose(1,2)
            owner=m.rule['owner'][i]
            if owner==i:
                shared[i]=tuple((state@w[i]).view(1,-1,2,8).transpose(1,2) for w in (m.wk,m.wv))
            y,_=self(mod,q,*shared[owner],scaling=.35)
            state=state+.6*(y.flatten(2)@m.wo[i])
        return (state@m.out)[:,-last:],None


class ToyPage:
    def __init__(self):
        self.s=2; self.N=9; self.start=self.s+self.N
        self.idx=0; self.src='synthetic'; self.qs=[dict(id='fake')]
        mods=[object() for _ in range(5)]
        m=self.model=SimpleNamespace(ends=[0],mods=mods,layers={id(q):i for i,q in enumerate(mods)},
                 rule=dict(global_unused=[],full=[2,3,4],owner=[0,1,2,2,2],sources={'global':[2]},
                           window=512,price=[64,64,128]),tag='toy')
        m.emb=torch.randn(30,32)
        m.out=torch.randn(32,31)/math.sqrt(32)
        m.wq,m.wk,m.wv,m.wo=[torch.randn(5,32,d)/math.sqrt(32) for d in (32,16,16,32)]
        self.full=[tuple(torch.randn(1,2,self.start,8) for _ in range(2)) for i in range(3)]
        self.noise=[tuple(torch.randn_like(y) for y in x) for x in self.full]
    def kv(self,i,a):
        out=[]
        for y,e,b in zip(self.full[i],self.noise[i],a):
            z=y.clone()
            z[:,:,self.s:]+=e[:,:,self.s:]*(1.4/b)
            out.append(z)
        return tuple(out)
    def layout(self,lo):
        return self.full if lo is None else [self.kv(i,a) for i,a in enumerate(lo)]
    def teacher(self):return [dict(ids=[6,7,8],eos=True)]
    def seq(self,turn):return [1,2,3,4,5]


def synthetic():
    p=ToyPage()
    c=[[1,1],[1,1],[4,4]]
    menu=[[(1,1),(1,2),(2,1),(2,2)],[(1,1),(1,2),(2,1)],[(3,3),(4,4),(5,5)]]
    meta=dict(anchor=c,menu=menu,width=[1,1,2],cap=20,S=2,readers=[2,3,4],
              parents=['synth'+str(i) for i in range(12)])
    ref=dict(T=4,length=8,src=p.src,qid='fake')
    with patch.dict(sys.modules,{'engine4':SimpleNamespace(Read=ToyRead)}),torch.no_grad():
        x,T=cm.teacher(p)
        assert T==4 and x[0].tolist()==[1,2,3,4,5,6,7,8]
        zf=cm.forward(p,x,T)
        other=cm.triplet(p,x,T,zf,c,[[2,1],*c[1:]],[*c[:2],[5,5]],budget=8)
        payload=fit.page(p,meta,ref)
        assert payload['max_time_bias']<1e-12
        assert max(payload['attention_error'])<5e-6
        assert payload['reverse_calls']==36
        assert other['R_later']!=0 and other['R_later']!=other['R_all']
        for y in ('G','R_later','R_all'):
            assert abs(other[y]-payload['I'][y][0][2][2])<1e-6
        for i,acts in enumerate(menu):
            for j,act in enumerate(acts):
                F=[[16,16]]*3
                def value(flag,action):
                    lo=p.full.copy() if flag else p.layout(c)
                    lo[i]=p.kv(i,action)
                    return cm.loss(zf,cm.Capture(p,lo).run(x,T))
                for flag,k in [(True,'CF'),(False,'CC')]:
                    expected=value(flag,act)-value(flag,c[i])
                    assert abs(payload['U'][k][i][j]-float(expected))<1e-10
                if i!=2:
                    for b,center in enumerate(menu[-1]):
                        result=cm.triplet(p,x,T,zf,c,[act if r==i else q for r,q in enumerate(c)],
                                          [*c[:-1],center],budget=8)
                        for k,r in [('G','G'),('R_later','R_later'),('R_all','R_all'),
                                    ('Pc','P_cross'),('Fc','F_cross')]:
                            assert abs(payload['I'][k][i][j][b]-result[r])<3e-6
        self_check=cm.triplet(p,x,T,zf,c,c,c,budget=8)
        assert self_check['R_later']==self_check['R_all']==self_check['G']==0
        assert cm.teacher(p,True)[1]==1
        z1=cm.forward(p,x[:,:5],1)
        first=cm.triplet(p,x[:,:5],1,z1,c,[[2,1],*c[1:]],[*c[:2],[5,5]],budget=7)
        assert len(first['a'])==7
    pgs=[dict(payload,src=str(i)) for i in range(12)]
    layouts,detail=dp.audit(meta,pgs)
    assert len(detail['drop_pages'])==79
    assert all(len(k)==3 for k in layouts.values())
    assert all(not m['omit1']['different'] and not m['omit2']['different'] for m in detail['methods'].values())
    json.dumps([payload,layouts,detail],allow_nan=False)
    row=payload['audit']['extra']['finite_later']
    assert row[0]['cosine']>.99
    print('T=4 no_grad nested VJP and T=1, direct vs grid & 79 folds passed',
          'max replay residual',max(payload['attention_error']),'FD cosine',row[0]['cosine'])


def real_menu():
    """Use the actual locked menus and widths only, never a model outcome."""
    import core9
    m=ToyPage().model
    m.rule.update(price=[64*(1+int(i in (4,9,14))) for i in range(15)],
                  full=list(range(4,35,5)),owner=list(range(15))+[14 if i%5==4 else 13 for i in range(15,35)],
                  sources={'global':[4,9,14]})
    m.tag='B'
    m.mods=[object() for _ in range(35)]
    m.layers={id(q):i for i,q in enumerate(m.mods)}
    # Small synthetic network. Actual depth, ownership and menu, synthetic head widths.
    m.wq,m.wk,m.wv,m.wo=[torch.randn(35,32,d)*.07 for d in (32,16,16,32)]
    p=ToyPage()
    p.model=m
    p.full=[tuple(torch.randn(1,2,p.start,8) for _ in range(2)) for i in range(15)]
    p.noise=[tuple(torch.randn_like(y) for y in x) for x in p.full]
    ref=dict(T=4,length=8,src=p.src,qid='fake')
    for cap in (54,45):
        meta=fit.build_meta(m,cap,12)
        with patch.dict(sys.modules,{'engine4':SimpleNamespace(Read=ToyRead)}),torch.no_grad():
            pg=fit.page(p,meta,ref)
        expect=2*sum(map(len,meta['menu']))-15+3+11
        assert pg['forward_calls']==expect
        pgs=[dict(pg,src=str(i)) for i in range(12)]
        layouts,detail=dp.audit(meta,pgs)
        assert all(core9.units(m.rule['price'],lo)==cap for lo in layouts.values())
        assert all(not m['omit1']['different'] and not m['omit2']['different'] for m in detail['methods'].values())
        assert len(detail['drop_pages'])==79
        import c9audit
        review=c9audit.numerical(json.loads(json.dumps(meta)),pgs,layouts,detail)
        assert review['comparisons']['denominator']>0
        print('B synthetic',cap,'readers',meta['readers'],'actions',sum(map(len,meta['menu'])),
              'calls',pg['forward_calls'],'methods',len(layouts),'stored_bytes',len(json.dumps(pg)))

def engine_replay():
    """Exercise original R8 Read plumbing on CPU; model/loading/SDPA are explicit fakes."""
    import importlib.util
    from types import ModuleType
    from pathlib import Path
    engine=fit.ROOT.parent/'R8'/'engine4.py'
    if not engine.is_file():return
    p=ToyPage()
    m=p.model
    m.L=len(m.mods)
    config=SimpleNamespace(model_type='gemma4_text')
    m.mods=[SimpleNamespace(config=config) for i in range(m.L)]
    m.layers={id(mod):i for i,mod in enumerate(m.mods)}
    class Net:
        def __init__(self):
            self.config=SimpleNamespace(text_config=config)
        def __call__(self,input_ids,position_ids,past_key_values,logits_to_keep,**kwargs):
            assert position_ids.tolist()==[list(range(p.start,p.start+input_ids.shape[1]))]
            state=m.emb[input_ids]
            shared={}
            for i,mod in enumerate(m.mods):
                q=(state@m.wq[i]).view(1,-1,4,8).transpose(1,2)
                owner=m.rule['owner'][i]
                if i==owner:
                    shared[i]=tuple((state@w[i]).view(1,-1,2,8).transpose(1,2) for w in (m.wk,m.wv))
                y,_=functions['sdpa'](mod,q,*shared[owner],scaling=.35,is_causal=True)
                state=state+.6*(y.flatten(2)@m.wo[i])
            return SimpleNamespace(logits=(state@m.out)[:,-logits_to_keep:],past_key_values=past_key_values)
    def sdpa(mod,q,k,v,mask,**kw):
        assert kw.get('is_causal') is False
        out=torch.nn.functional.scaled_dot_product_attention(q,k.repeat_interleave(2,1),
                              v.repeat_interleave(2,1),mask,scale=kw['scaling'])
        return out.transpose(1,2).contiguous(),None
    class LocalTorch:
        def __getattr__(self,k):return getattr(torch,k)
        def tensor(self,*a,**kw):
            if kw.get('device')=='cuda':kw['device']='cpu'
            return torch.tensor(*a,**kw)
    m.net=Net()
    functions={'sdpa':sdpa}
    tr=ModuleType('transformers')
    tr.DynamicCache=lambda **kw:None
    util=ModuleType('transformers.modeling_utils')
    util.ALL_ATTENTION_FUNCTIONS=functions
    shim=SimpleNamespace(digest=None,plan=None,key_id=None)
    spec=importlib.util.spec_from_file_location('engine4',engine)
    module=importlib.util.module_from_spec(spec)
    c=[[1,1],[1,1],[4,4]]
    with patch.dict(sys.modules,{'transformers':tr,'transformers.modeling_utils':util,
                                'engine4':module,'prior':shim}),torch.no_grad():
        spec.loader.exec_module(module)
        module.torch=LocalTorch()
        for L in (8,33):
            x=torch.tensor([[1]*L]);T=4
            zf=cm.forward(p,x,T)
            z=cm.forward(p,x,T,c)
            _,rr=cm.readers(p)
            w=cm.bucket(zf.double().softmax(-1))
            zj,q,a,J,err=cm.jacobian(p,x,T,p.layout(c),rr,w)
            assert torch.equal(z,zj) and functions['sdpa'] is sdpa
            assert max(float(e) for e in err.values())<5e-6
            assert all(v.shape==(8,4*L*8) and v.norm()>0 for v in J.values())
    print('R8 Read hook with synthetic SDPA/model, T=4 and suffix L=8,33 passed')

if __name__=='__main__':
    torch.manual_seed(8122817)
    torch.set_num_threads(1)
    geometry()
    dptest()
    synthetic()
    if (fit.ROOT/'cal0.json').is_file():real_menu()
    engine_replay()

