"""Execution on input-only files. Prediction and intervention are distinct, immutable phases."""
from adapter16 import *
from render16 import render,route
from collections import defaultdict
import itertools,numpy as np
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def line(o):return json.dumps(o,allow_nan=False,separators=(',',':'))+'\n'
def publish(p,payload):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.'+str(os.getpid())+'.part')
    with tmp.open('xb')as f:
        f.write(payload);f.flush();os.fsync(f.fileno())
    os.link(tmp,p);tmp.unlink()
def write(p,o):publish(p,line(o).encode())
def cols(z):return z.float().cpu().tolist()
def setup(tag):
    p=read('runtime/cal_'+tag+'_a.json')
    return p['sel'],{k:tuple(torch.tensor(t,device='cuda',dtype=torch.float64) for t in p[k])for k in ['number','letter']}
def panels(split):
    manifest=read('input/manifest.json')
    assert manifest==read('protocol/expected_manifest.json')
    f=Path('input')/(split+'_inputs.jsonl')
    assert sha(f)==manifest['files'][f.name]['sha256']
    d=defaultdict(list)
    for s in f.read_text().splitlines():
        r=json.loads(s)
        d[r['parent'],r['vocab']].append(r)
    return {key:route(d[key])for key in sorted(d)}
def subsets(groups):
    strata=defaultdict(list)
    for (k,v),items in groups.items():
        if v!='number':continue
        x=items[0];a,b=x['focus_rows']
        s=[r.strip().split(' ')[1]for r in x['first'].splitlines()]
        t=[r.strip().split(' ')[1]for r in x['second'].splitlines()]
        assert s[a]==t[a] and s[b]==t[b]
        others=any(s[i]!=t[i] for i in range(4) if i not in (a,b))
        strata[a,b,others].append(k)
    assert len(strata)==12 and len(set(len(v)for v in strata.values()))==1
    return {str(k):sorted(v)for k,v in strata.items()}
def layerset(group):return {b for s in subsets(group).values()for b in s[:4]}
def masked_select(xs,src,which,idx,owners=None,normalize=None):
    out=[];norms=[]
    for l,(a,b)in enumerate(xs):
        new=[]
        for t,w in enumerate((a,b)):
            if t not in which or (owners is not None and l not in owners):
                new.append(w);continue
            u=w[:,:,idx];v=src[l][t][:,:,idx]
            if normalize is not None:
                # Euclidean norm after K projection, norm and RoPE, per physical writer and table.
                ref=normalize[l][t][:,:,idx].float()-u.float()
                step=v.float()-u.float()
                norm=lambda y:y.flatten(1).norm(dim=1).view(-1,1,1,1)
                v=(u.float()+step*(norm(ref)/norm(step).clamp_min(1.e-20))).to(u.dtype)
            z=w.clone();z[:,:,idx]=v;new.append(z)
            norms.append((u.float()-v.float()).square().flatten(1).sum(-1))
        out.append(tuple(new))
    return out,torch.stack(norms).sum(0).sqrt()
def mix(arm,n,w,mir,extra,o):
    i=o['code'];r=o['focus_rows']; all_=list(range(len(n)))
    if arm in ('Kswap','Vswap','KVswap'):return masked_select(n,mir,{'Kswap':[0],'Vswap':[1],'KVswap':[0,1]}[arm],i)
    if arm in ('Kearly','Kmid','Klate'):return masked_select(n,mir,[0],i,owners=set(np.array_split(all_,3)[('Kearly','Kmid','Klate').index(arm)].tolist()))
    if arm=='Kself':return masked_select(n,n,[0],i)
    if arm=='Kfocus':return masked_select(n,mir,[0],[i[z]for z in r])
    if arm=='Krest':return masked_select(n,mir,[0],[i[z]for z in range(4)if z not in r])
    if arm=='Kbox':return masked_select(n,mir,[0],o['box'])
    if arm=='Kother':return masked_select(n,mir,[0],[z for z in range(*o['v'])if z not in i])
    if arm in ('Knull','Knorm'):return masked_select(n,extra,[0],i,normalize=mir if arm=='Knorm' else None)
    if arm=='Restore':return masked_select(w,n,[0],i)
    if arm=='Erase':return masked_select(n,w,[0],i)
    if arm=='Unrel':return masked_select(n,extra,[0,1],list(range(*o['v'])))
    raise ValueError(arm)
def projections(e,grad,saveall=False):
    a=e.records[e.sel];row,digit=e.offsets
    out,info=edits(a['L'],a['W'],a['V'],e.fr,e.fq,e.ids,row=row,digit=digit,Q=a['Q'],K=a['K'],scale=a['scale'],donor=e.mirror,w32=a['W32'],liveblocks=a['liveblocks'])
    keys=['invalid','native_excess','qk_native_err','algebra_err','cross_err','hlh_err','qk_identity_err']
    errs=torch.stack([info[k].double().amax() for k in keys]).tolist()
    if any(v!=0 for v in errs[:3]) or max(errs[3:])>1.e-10:raise ArithmeticError((keys,errs))
    assert bool(a['good']) and info['cross_path_err'].max().item()==0
    O=e.m.lm.layers[e.sel].self_attn.o_proj.weight.float()
    labels=list(out)
    # Project the FP64 head update through the same frozen linear map. Delta is added once in FP32.
    flat=torch.stack([out[k].flatten(-2) for k in labels])
    ds=torch.matmul(flat.float(),O.T)
    delta=dict(zip(labels,ds.unbind(0)))
    r=info.pop('r')
    gdiff=delta['G']-delta['A']
    info['projected_opposite']=(gdiff[:,e.fq].sum(1)).norm(dim=-1)
    rr=F.linear(r.flatten(1).double(),O.double())
    info['r_norm']=rr.norm(dim=-1)
    # Sum of per-head norms without storing any dense per-token Jacobian.
    if saveall:
        heads=O.reshape(O.shape[0],r.shape[1],-1)
        parts=torch.einsum('bhd,ohd->bho',r.float(),heads)
        info['sum_head_norm']=parts.norm(dim=-1).sum(-1)
        info['projection_roundoff']=(parts.sum(1).double()-rr).norm(dim=-1)
    rng=torch.Generator(device='cuda').manual_seed(int(e.o['input_sha'][0][:12],16))
    v0=torch.randn(delta['G'].shape,device='cuda',dtype=torch.float32,generator=rng)
    delta['Random']=v0/v0.norm(dim=-1,keepdim=True).clamp_min(1.e-12)*delta['G'].norm(dim=-1,keepdim=True)
    preds=[]
    if grad:
        g=e.gradient[:,e.fq]
        emb=e.m.net.lm_head.weight[e.cand[e.ids[:,e.fr]]].float()
        w=emb[:,0]-emb[:,1]
        old=e.post.float().view(e.B,4,-1)
        cand=e.cand[e.ids[:,e.fr]]
        fn=e.z[:,cand[0]].view(e.B,4,2)[:,e.fq]
        assert torch.equal(cand,cand[:1].expand_as(cand))
        f=fn[:,:,0]-fn[:,:,1]
        response={}
        for name in ['A','G']:
            d=delta[name][:,e.fq]
            eff=(old[:,e.fq]+d).to(e.post.dtype).float()-old[:,e.fq]
            response[name]={'vjp':(g*d).sum(-1),'actual_vjp':(g*eff).sum(-1),
               'unembed':(w[:,None,:]*d).sum(-1),'shuffle':(g.flip(1)*d).sum(-1),
               'random':(g*v0[:,e.fq]/v0[:,e.fq].norm(dim=-1,keepdim=True).clamp_min(1.e-12)*d.norm(dim=-1,keepdim=True)).sum(-1)}
        dx=(info['D_G']-info['D_N']).mean(1)
        response['A']['local']=torch.zeros_like(f)
        response['G']['local']=torch.stack((dx,-dx),-1)
        values={name:{arm:v.cpu().tolist() for arm,v in mp.items()}for name,mp in response.items()}
        info['linearGA']=(g.double()*torch.stack((rr,-rr),1)).sum(-1)
        for b in range(e.B):
            preds.append(dict(physical_N=f[b].cpu().tolist(),pred={k:{arm:values[arm][k][b]for arm in ('A','G')}for k in values['A']}))
    return delta,info,preds
def geom(e):
    # Preserve all reader scores in physical coordinates; offline alignment uses only scoring data.
    return {k:torch.stack([v[k]for v in e.records.values()],1).float().cpu().numpy() for k in ('L','W')}
def diagnostic(e,info):
    d={k:v.detach().cpu().numpy().tolist() for k,v in info.items()}
    return [{k:v[j]for k,v in d.items()}for j in range(e.B)]
class Routine:
    def __init__(self,m,modality,run):
        self.e=Engine(m);self.e.sel,self.tables=setup(m.tag)
        self.meta=dict(model=m.tag,modality=modality,run_id=run)
    def bind(self,items,variant):
        self.variant=variant
        e=self.e
        o=render(e.m.proc,e.m.tag,items,variant)
        self.raw=items
        e.set(o,items)
        self.o=o
        e.offsets=self.tables[items[0]['vocab']]
        self.time={};self.at=time.time()
        self.data={};self.pred=[];self.diagnostics={};self.nums={}
        self.geo={}
    def header(self,i):
        k=self.raw[i];o=self.o
        return dict(self.meta,id=k['id'],parent=k['parent'],vocab=k['vocab'],input_sha=o['input_sha'][i],
                    cand=o['cand'],variant=self.variant,layer=self.e.sel)
    def record(self,name,z,fin):
        res=self.e.decode(z,fin)
        self.data[name]=[dict(self.header(j),arm=name,status='ok',**u)for j,u in enumerate(res)]
        self.time[name]=time.time()-self.at;self.at=time.time()
    def simple(self,name,xs,hide=''):
        e=self.e
        root=e.ask(xs,hide)
        z,f=e.end(root)
        self.record(name,z,f)
    def group(self,name,xs,arms=(),grad=False,capture_all=False,hide='',check=False):
        e=self.e
        root=e.ask(xs,hide)
        z,f=e.end(root,'all' if capture_all else e.sel,grad=grad)
        if capture_all:self.geo[name]=geom(e)
        e.z=z
        ds,info,pr=projections(e,grad,saveall=grad)
        if pr:self.pred=[dict(self.header(j),**x)for j,x in enumerate(pr)]
        self.diagnostics[name]=diagnostic(e,info)
        self.record(name,z,f)
        if check:
            native,fs=e.end(root)
            assert torch.equal(z,native)and diff(f,fs)==0
            trial=e.decode(native,fs)
            assert all(v['tokens']==w['tokens']for v,w in zip(trial,self.data[name]))
            self.nums[name+'_sham_gap']=0
        del f
        for key in arms:
            label=key if name=='N'else name+key
            if self.variant=='bridge':label=key
            z1,f1=e.end(root,delta=ds[key].reshape(4*e.B,1,-1))
            self.record(label,z1,f1)
            if key in ['A','G','QK','Qonly','Konly','Random']:
                for i in range(e.B):
                    for j in range(4):
                        if j not in e.fq:
                            assert self.data[label][i]['tokens'][j]==self.data[name][i]['tokens'][j],(label,'non-target')
            del f1
        del e.z
        e.post=None
    def build(self,phase,deep=False,check=False):
        e=self.e;o=self.o
        n=e.prefix('Btwo' if phase=='bridge' else 'N')
        if phase=='simple':
            self.simple('N',n);return
        if phase=='bridge':
            self.group('N',n,[],hide='Bdirect')
            l0=e.records[e.sel]['L'].double(); vv=e.records[e.sel]['V']
            self.simple('one',e.prefix('Bone'),'Bt')
            self.group('two',n,['A','G'],hide='Bt')
            rec=e.records[e.sel]
            assert torch.equal(vv,rec['V'])
            l2=rec['L'].double()
            common=lambda l:l.mean(1,keepdim=True)
            dc=l0-common(l0)
            cur=rec['W'].double()
            ck=e.ask(n,'Bt')
            for key,L in [('restore_mean',l2+common(l0)-common(l2)),('restore_diff',common(l2)+dc),('restore_all',l0),('wrong_query',common(l2)+dc.roll(1,1))]:
                upd=L.softmax(-1)*cur.sum(-1,keepdim=True)-cur
                h=torch.einsum('bqhc,bhcd->bqhd',upd,vv.double())
                delta=F.linear(h.flatten(-2).float(),e.m.lm.layers[e.sel].self_attn.o_proj.weight.float()).view(e.B*4,1,-1)
                z,tail=e.end(ck,delta=delta)
                self.record(key,z,tail)
            del ck,tail
            self.simple('cut',e.prefix('Bcut'),'Bt')
            self.simple('reopen',n,'')
            start,stop=o['bridge'][1]
            swapped,_=masked_select(n,take(n,e.mirror),[0,1],list(range(start,stop)))
            self.simple('mirror',swapped,'Bt')
            wrong_o=dict(o);other=render(e.m.proc,e.m.tag,self.raw,'unrelated')
            assert other['p']==o['p']
            a,b=o['p']; wrong_o['prefix']=o['prefix'].clone()
            wrong_o['prefix'][:,a:b]=other['prefix'][:,a:b]
            e.set(wrong_o,self.raw);wrong=e.prefix('Btwo')
            e.set(o,self.raw)
            assert diff(wrong,n,slice(start,stop))>0 and diff(wrong,n,slice(*o['v']))==0
            false,_=masked_select(n,wrong,[0,1],list(range(start,stop)))
            self.simple('wrong',false,'Bt')
            assert diff(n,e.prefix('Bone'),slice(*o['v']))==0
            offer=e.m.proc.tokenizer.encode('Choose one digit from 5, 6, 7, 8.\n',add_special_tokens=False)
            e.q=torch.cat((e.q.new_tensor(offer)[None].expand(e.q.size(0),-1),e.q),1)
            self.simple('format_direct',n,'Bdirect')
            self.simple('format_two',n,'Bt')
            e.set(o,self.raw)
            return
        extras=['C4','Row','Digit','Wrong'] if phase in ('main','deep','style')else []
        if phase=='style':
            self.group('N',n,extras);return
        if phase=='deep':
            extras+=['C4in','C4out','Qonly','Konly','QK','Shuffle','Random']
        self.group('N',n,[] if phase=='predict' else ['A','G']+extras,
                   grad=(phase=='predict' or (phase=='deep' and check)),capture_all=(phase=='predict'),check=check)
        if phase in ('predict','ag'):return
        w=e.prefix('W0')
        mir=take(n,e.mirror)
        assert torch.equal(o['prefix'][:,o['v'][0]:],o['prefix'][e.mirror,o['v'][0]:])
        leak=diff(w,take(w,e.mirror),slice(*o['v']))
        if leak:raise RuntimeError(('W0 state leakage',leak))
        self.nums['cut']=leak
        if phase=='deep':
            self.group('W0',w,['A','G'],capture_all=True)
            self.simple('WR10',n,'R0')
            self.simple('WR00',w,'R0')
            assert self.data['WR00'][0]['scores']==self.data['WR00'][2]['scores'] and self.data['WR00'][1]['scores']==self.data['WR00'][3]['scores']
            assert all(self.data['WR00'][j]['tokens']==self.data['WR00'][j+2]['tokens'] for j in range(2))
            both=e.ask(w,'R0')
            y=e.end(both)[0].view(4,4,-1)
            assert torch.equal(y[:2],y[2:])
            self.nums['WR00']=0
        else:self.simple('W0',w)
        choices=['Kswap','Vswap']
        if phase=='deep':
            choices+=['KVswap','Kfocus','Krest','Kbox','Kother','Kself','Unrel','Knull','Knorm','Kearly','Kmid','Klate','Restore','Erase']
        alt=None
        for label in choices:
            if label in ('Unrel','Knull'):
                alt_o=render(e.m.proc,e.m.tag,self.raw,'unrelated'if label=='Unrel'else'nondonor')
                assert alt_o['v']==o['v'] and torch.equal(alt_o['prefix'][:,o['v'][0]:],o['prefix'][:,o['v'][0]:])
                e.set(alt_o,self.raw);alt=e.prefix()
                e.set(o,self.raw)
            a,g=mix(label,n,w,mir,alt,o); self.nums[label+'_norm']=cols(g)
            if phase=='deep' and label=='Kswap':
                self.group('Kswap',a,['A','G'],capture_all=True)
            else:self.simple(label,a)
            if label=='Kself':
                for t,r in zip(self.data[label],self.data['N']):assert t['tokens']==r['tokens'] and t['scores']==r['scores']
            del a
    def collect(self):
        diags=[dict(self.header(i),focus_rows=self.e.fr,focus_questions=self.e.fq,positions={k:self.o[k]for k in ('p','v','code','box')},
                arms={k:v[i] for k,v in self.diagnostics.items()},numerics=self.nums,time=self.time)for i in range(len(self.raw))]
        return dict(obs=[r for a in self.data.values() for r in a],pred=self.pred,diag=diags)
