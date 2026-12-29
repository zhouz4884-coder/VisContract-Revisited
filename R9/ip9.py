"""Control the role of the gain in a separate encoder and reader. Real file headers and indices are unchanged."""
from pathlib import Path
import sys,math,torch,hashlib
import engine4 as e,core9 as c,quant as q,low_archive as ar,archive,dialog_io as dc,c9math as h
from transport9 import configure
def specs(cap):
    x=c.read(f'SearchB/c{cap}/final.json')['selected']
    d={'ls':(x['C0'],'ls'),'ip':(x['C0'],'ip'),'floor':(c.read('floors.json')['B'][cap]['floor_k'],'ls')}
    d['both']=(d['floor'][0],'ip')
    d['replay']=(x['C0'],'replay')
    if cap=='45':
        for mode in ('private','shared','wide','local','v','kv','one'):d[mode]=(x['C0'],mode)
        for key in ('CF','CC','CG','CS_best'):d[key]=(x[key],'ls')
    assert len(d)<=16
    return d
def active(i,side,b,mode):
    G=(4,9,14)
    if side==1:return mode in ['v','kv']and i in G
    return {'private':i in [4,9],'shared':i==14,'wide':True,'local':i not in G,'ls':False,
            'ip':i in G,'kv':i in G,'v':False,'replay':False,'one':i in G and b==1}[mode]
def patched(p,plan,raw,mode):
    if mode in ('replay','ls'):return raw
    data=bytearray(raw);pos=4*(8+p.model.L+5*len(plan))
    for i,pair in enumerate(plan):
        for side,b in enumerate(pair):
            x=p.full[i][side][:,:,p.s:];hh,d=x.shape[1::2];pos+=2*p.s*hh*d
            if active(i,side,b,mode):
                mu,v,t=q.prepare(x,i,side);vals,cuts=q.centers(b,x.device)
                u=vals[torch.bucketize(t,cuts,out_int32=True)]
                ip=v.square().sum(-1)/(v*u).sum(-1).clamp_min(1.e-12)
                ls=(u*v).sum(-1)/u.square().sum(-1).clamp_min(1.e-12)
                s=pos+2*hh*d;f=s+2*hh*p.N
                assert raw[s:f]==q.pack(ls.half()) and torch.isfinite(ip.half()).all()
                data[s:f]=q.pack(ip.half())
            pos+=q.rate(d,hh,p.N,b)
    assert pos==len(raw)==len(data)
    return data
def adapt(m,raw,mode,plan,s,N):
    pos=4*(8+m.L+5*len(plan));b=bytearray(raw)if mode=='replay'else raw
    if mode=='replay':
        for i,pair in enumerate(plan):
            hh=m.rule['heads'];d=m.rule['price'][i]//(4*hh)
            for side,n in enumerate(pair):
                pos+=2*s*hh*d
                if i in [4,9,14]and n==1 and not side:
                    start=pos+2*hh*d;end=start+2*hh*N
                    gain=torch.frombuffer(b,dtype=torch.float16,count=hh*N,offset=start)
                    gain.copy_((gain.float()/(1/d+(1-1/d)*2/math.pi)).half())
                pos+=q.rate(d,hh,N,n)
        assert pos==len(b)
    return ar.parse(m,b)
def solid(d,m):
    for j,p in enumerate(c.pages(m,'side')):
        t=c.cuda();files={};path=d/'files'/str(p.idx);path.mkdir(parents=True)
        for cap in ('45','54'):
            old={}
            for name,(v,mode)in specs(cap).items():
                k=c.identity(v)
                if k not in old:old[k]=p.packet(v)
                raw=patched(p,v,old[k],mode);tag=cap+'_'+name
                assert len(raw)==c.bill(m.rule,v,p.N,p.s)
                fn=path/(tag+'.bin')
                with fn.open('xb')as f:f.write(raw)
                files[tag]=dict(bytes=len(raw),sha=c.digest(fn))
        c.write(d/f'i{j:04d}.json',dict(index=p.idx,src=p.src,s=p.s,N=p.N,files=files,elapsed=c.cuda()-t))
        print(j,p.idx,round(c.cuda()-t,2),flush=True)
def obtain(m,src,j,cap):
    r=c.read(src/f'i{j:04d}.json');pk={}
    for name,(v,mode) in specs(cap).items():
        k=cap+'_'+name;raw=(src/'files'/str(r['index'])/(k+'.bin')).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['files'][k]['sha']
        pk[name]=adapt(m,raw,mode,v,r['s'],r['N'])
    return pk
def geometry(qs,alpha,k0,k1):
    # Bernoulli partition KL is logits softplus difference, without dividing by 1-alpha
    s0=qs@k0.transpose(-2,-1);s1=qs@k1.transpose(-2,-1)
    p=s0.softmax(-1);d=s1.logsumexp(-1)-s0.logsumexp(-1)
    cond=(p*(s0-s1)).sum(-1)+d
    a=alpha.squeeze(-1)
    mass=torch.logaddexp(a.log()+d,torch.log1p(-a))-a*d
    return torch.stack([a.mean(),mass.mean(),(a*cond).mean(),cond.mean(),((s1.argmax(-1)==s0.argmax(-1)).float()).mean(),d.mean()])
def fixed(d,m,src):
    rr=m.rule['full']
    for j,p in enumerate(c.pages(m,'side')):
        t=c.cuda();turns=[];pk={cap:obtain(m,src,j,cap)for cap in ['45','54']}
        for seq in p.histories():
            x=torch.tensor([seq],device='cuda')
            ctrl=h.Capture(p,p.full,rr,grad=True);zf=ctrl.run(x,1);res={}
            for cap,pack in pk.items():
                for name,(start,bl)in pack.items():
                    assert start==p.start
                    y=h.Capture(p,bl).run(x,1)
                    local=[]
                    for i in rr:
                        src_id=m.rule['owner'][i]
                        o=p.full[src_id][0][0,:,p.s:].float();k=bl[src_id][0][0,:,p.s:].float()
                        local.append(geometry(ctrl.q[i].double(),ctrl.alpha[i].double(),o.double(),k.double()))
                    res[cap+'_'+name]=dict(kl=float(h.loss(zf,y)),att=torch.stack(local).tolist())
            turns.append(dict(history=c.identity(seq),raw=res))
        c.write(d/f'i{j:04d}.json',dict(index=p.idx,src=p.src,turns=turns,elapsed=c.cuda()-t,peak=torch.cuda.max_memory_allocated()))
        print(j,p.idx,round(c.cuda()-t,2),flush=True)

def readback(d,m,src):
    docs=c.read('dialog96.json')
    for j,idx in enumerate(c.SPLIT['side']):
        t=c.cuda();orig=c.read(Path('../R8/BankB')/f'i{idx:04d}.json');a=c.read(src/f'i{j:04d}.json')
        assert orig['src']==a['src']==docs[idx]['sha']and idx==a['index']
        q1,q2=[q['q']for q in docs[idx]['qs']];sep=orig['sep']
        u=dc.suffix(m,sep,q1);answers={};single={}
        for cap in ['45','54']:
            pk=obtain(m,src,j,cap)
            def go(tags,out,batch):
                v=[pk[k]for k in tags]
                v+=[v[0]]*(batch-len(v))
                ctrl=ar.replay(m,v)
                y=ctrl.answer_rows([u]*len(v))[1]
                vv=[dc.suffix(m,sep,q1,b['text'],q2) for b in y]
                z=ctrl.answer_rows(vv)[1]
                assert y[0]==y[-1] and z[0]==z[-1]
                for key,l,r,o in zip(tags,y,vv,z):
                    out[cap+'_'+key]=dict(first=l,own=o,hashes=[c.identity(u),c.identity(r)])
            go(list(pk),answers,17)
            for key in ('ls','ip','floor','both'):go([key],single,1)
        c.write(d/f'i{j:04d}.json',dict(index=idx,src=a['src'],qids=orig['qids'],answers=answers,
              checks=single,elapsed=c.cuda()-t,peak=torch.cuda.max_memory_allocated()))
        print(j,idx,round(c.cuda()-t,2),flush=True)
@torch.no_grad()
def run(job,mode,src=None):
    configure();m=e.Model('B');d=Path(job);d.mkdir()
    torch.set_num_threads(1);removed=archive.strip(m)if mode=='read'else []
    c.write(d/'env.json',dict(**c.stamp(m,__file__),proposal=c.digest('ip9_plan.zh.md'),removed=removed,side=c.digest('side_split.json'),
        arms={k:specs(k)for k in ['45','54']},source=c.digest(Path(src)/'env.json')if src else None))
    if mode=='write':solid(d,m)
    else:{'read':readback,'fixed':fixed}[mode](d,m,Path(src))
    print('completed',len(c.SPLIT['side']))
if __name__=='__main__':run(*sys.argv[1:])
