"""Frozen codes, same byte tariff. Only key-row scales may change. No suffix inputs to encode()."""
from pathlib import Path
import torch,sys,numpy as np,hashlib,struct
import core9 as c,engine4 as e,c9math as h,quant as q,low_archive as ar,dialog_io as dc,archive
from types import SimpleNamespace
from tri9 import shaZ
def source_map(m):
    own=m.rule['owner'];return {i:[r for r,v in enumerate(own)if v==i]for i in m.rule['sources']['global']}
def inputs(p,x,layout=None):
    w=h.Capture(p,p.full if layout is None else layout,p.model.rule['full'])
    z=w.run(x,1)
    return z,{i:w.q[i][:,x.size(1)-1::x.size(1)].contiguous() for i in w.q}
def learn(m):
    qs=[];doc=[]
    for p in c.pages(m,'cal'):
        x,hist=h.teacher(p,True)
        z,qq=inputs(p,x);qs.append(qq)
        doc.append(dict(src=p.src,suffix=c.identity(x[0].tolist()),queries={k:shaZ(v) for k,v in qq.items()}))
    U={}
    for s,rs in source_map(m).items():
        QQ=[torch.cat([v[i]for v in qs],dim=1)for i in rs]
        for which,t in [('self',QQ[0]),('all',torch.cat(QQ,1))]:
            # Quantizer works in rotated coordinates, q @ R dot x @ R = q dot x.
            z=t@q.rotation(t.size(-1),s,0,t.device)
            U[s,which]=z.transpose(-1,-2)@z
            assert (torch.diagonal(U[s,which],dim1=-1,dim2=-2).sum(-1)>0).all()
    return U,doc
def key(p,s,b,U):
    x=p.full[s][0][:,:,p.s:];mean,v,t=q.prepare(x,s,0)
    vals,cuts=q.centers(b,x.device);ids=torch.bucketize(t,cuts,out_int32=True);u=vals[ids]
    ux=(u*v).sum(-1,keepdim=True);uu=u.square().sum(-1,keepdim=True)
    xx=v.square().sum(-1,keepdim=True)
    ls=ux/uu.clamp_min(1.e-12)
    norm=(xx/uu.clamp_min(1.e-12)).sqrt()
    ip=xx/ux.clamp_min(1.e-12)
    out=dict(ls=ls,norm=norm,ip=ip)
    for k in ['all','self']:
        a=u@U[s,k]
        den=(a*u).sum(-1,keepdim=True);num=(a*v).sum(-1,keepdim=True)
        g=torch.where(den>1.e-12,num/den.clamp_min(1.e-12),ls)
        out[k]=g
        if k=='all':
            trace=U[s,k].diagonal(dim1=-1,dim2=-2).mean(-1)[None,:,None,None]
            out['ridge']=(num+trace*ux)/(den+trace*uu).clamp_min(1.e-12)
    out={k:val.half()for k,val in out.items()}
    assert all(torch.isfinite(v).all()for v in out.values())
    return out,dict(cos2=float((ux.square()/(uu*xx).clamp_min(1.e-12)).mean()),b=b,
                    neg={k:float((v<0).float().mean())for k,v in out.items()})
def encode(p,plan,U,modes):
    blob=p.packet(plan);v=p.model.rule;assert len(blob)==c.bill(v,plan,p.N,p.s)
    packets={k:bytearray(blob)for k in modes}
    off=4*(8+v['n']+5*len(plan));meta={};patches=[]
    for i,x in enumerate(plan):
        for side,b in enumerate(x):
            hh,d=p.full[i][side].shape[1::2]
            off+=2*p.s*hh*d
            if side==0 and i in v['sources']['global']:
                codes,meta[i]=key(p,i,b,U);s=off+hh*d*2;t=s+2*p.N*hh
                assert blob[s:t]==q.pack(codes['ls'])
                patches.append((s,t))
                for name,packet in packets.items():
                    pick=name
                    if name=='first':pick='all' if i==v['sources']['global'][0]else'ls'
                    packet[s:t]=q.pack(codes[pick])
            off+=q.rate(d,hh,p.N,b)
    assert off==len(blob)and packets['ls']==blob
    for name,packet in packets.items():
        off=0
        for s,t in patches:
            assert packet[off:s]==blob[off:s];off=t
        assert packet[off:]==blob[off:]
    return packets,meta
def specs(m):
    if m.tag=='B':
        cc=c.read('Recal2/layouts.json')
        assert c.identity(cc['CC2'])==c.identity(c.read('SearchB/c54/final.json')['selected']['CS_best'])
        return {'base':cc['C0'],'strong':cc['CC2'],'low':c.anchors('B',45),'upper':c.anchors('B',72)}
    k=sum(m.rule['price'])//min(m.rule['price'])
    return {'base':c.anchors(m.tag,3*k),'low':c.anchors(m.tag,5*k//2)}
def packet_job(d,m,split):
    t=c.cuda();U,doc=learn(m);time_cal=c.cuda()-t
    meta={};spec=specs(m)
    for name,q0 in spec.items():
        for u in (['ls','self','all','ridge','ip','norm','first']if name=='base'else ['ls','all','ridge','ip','norm']):
            meta[name+'_'+u]=dict(plan=q0,encoder=u,base=name)
    floor=c.read('floors.json')[m.tag]
    for label,ww in floor.items():
        if int(label)==c.units(m.rule['price'],spec['base']):
            ww.update(flat_k=[[2,1]]*len(spec['base']),flat_v=[[1,2]]*len(spec['base']))
        for alias,pair in ww.items():
            name='f'+label+'_'+alias
            meta[name]=dict(plan=pair,encoder='ls',base=name)
    c.write(d/'env.json',dict(**c.stamp(m,__file__),split_name=split,arms=meta,cal=doc,seconds_cal=time_cal,
         U={str(k):shaZ(u)for k,u in U.items()},proposal=c.digest('gain_plan.zh.md'),floor=c.digest('floors.json'),codec=c.digest(ar.__file__)))
    for j,p in enumerate(c.pages(m,split)):
        t=c.cuda();files={};angle={}
        for name,q0 in spec.items():
            modes=[v['encoder']for v in meta.values()if v['base']==name]
            packets,angle[name]=encode(p,q0,U,modes)
            for u,raw in packets.items():
                k=name+'_'+u
                path=d/'files'/str(p.idx)/(k+'.bin');path.parent.mkdir(parents=True,exist_ok=True)
                with path.open('xb')as f:f.write(raw)
                files[k]=dict(bytes=len(raw),sha=c.digest(path))
        for name,mm in meta.items():
            if name not in files:files[name]=p.archive(mm['plan'],d/'files'/str(p.idx)/(name+'.bin'))
        c.write(d/f'i{j:04d}.json',dict(files=files,src=p.src,index=p.idx,N=p.N,s=p.s,angle=angle,sec=c.cuda()-t))
        print(j,p.idx,len(files),round(c.cuda()-t,2),flush=True)
    return j+1

def packets(d,m,source,j):
    keys=c.read(source/'env.json')['arms']
    r=c.read(source/f'i{j:04d}.json')
    pk={}
    for k,v in r['files'].items():
        b=(source/'files'/str(r['index'])/(k+'.bin')).read_bytes()
        assert hashlib.sha256(b).hexdigest()==v['sha']
        assert len(b)==v['bytes']==c.bill(m.rule,keys[k]['plan'],r['N'],r['s'])
        pk[k]=ar.parse(m,b)
    assert all(v[0]==r['N']+r['s']for v in pk.values())
    return pk,r
def point(queries,original,z,s,rr):
    a=original[0][0,:,s:].float()
    err=z[0][0,:,s:].float()-a
    target=a-a.mean(-2,keepdim=True)
    stats=[]
    for i in rr:
        qq=queries[i]
        x=qq@target.transpose(-1,-2);u=qq@err.transpose(-1,-2)
        stats.append(torch.stack([x.square().mean(),u.square().mean(),(x*u).mean()]))
    return torch.stack(stats)
def fixed(d,m,split,source):
    for j,p in enumerate(c.pages(m,split)):
        t=c.cuda();pk,r=packets(d,m,source,j)
        assert r['index']==p.idx and r['src']==p.src
        turns=[]
        for seq in p.histories():
            x=torch.tensor([seq],device='cuda')
            zf,qq=inputs(p,x);responses={};mom=[]
            for name,(_,blocks)in pk.items():
                pred=h.Capture(p,blocks).run(x,1)
                stats=torch.cat([point(qq,p.full[s],blocks[s],p.s,rr)for s,rr in source_map(m).items()])
                mom.append(stats)
                responses[name]=dict(z=shaZ(pred),loss=float(h.loss(zf,pred)),same=bool(zf.argmax()==pred.argmax()))
            for k,stats in zip(responses,torch.stack(mom).tolist()):responses[k]['stats']=stats
            turns.append(dict(history=c.identity(seq),zf=shaZ(zf),rows=responses))
        c.write(d/f'i{j:04d}.json',dict(index=p.idx,src=p.src,turns=turns,elapsed=c.cuda()-t,peak=torch.cuda.max_memory_allocated()))
        print(j,p.idx,len(pk),round(c.cuda()-t,1),flush=True)
    return j+1
def autonomous(d,m,split,source):
    docs=c.read('dialog96.json');env=c.read(source/'env.json')
    for j,ix in enumerate(c.SPLIT[split]):
        t=c.cuda();pk,r=packets(d,m,source,j)
        b=c.read(Path('../R8/Bank'+m.tag)/f'i{ix:04d}.json')
        assert docs[ix]['sha']==b['src']==r['src']==c.SPLIT['parents'][str(ix)]['sha'] and r['index']==ix
        q1,q2=[q['q']for q in docs[ix]['qs']]
        a=dc.suffix(m,b['sep'],q1);res={};checks={}
        def answer(keys,block,out):
            packets=[pk[k]for k in keys]
            if block:packets=packets+[packets[0]]*(block-len(packets))
            ctrl=ar.replay(m,packets);y=ctrl.answer_rows([a]*len(packets))[1]
            more=[dc.suffix(m,b['sep'],q1,t['text'],q2)for t in y]
            z=ctrl.answer_rows(more)[1]
            assert not block or(y[0]==y[-1]and z[0]==z[-1])
            for k,ai,bb,ci in zip(keys,y,more,z):
                out[k]=dict(first=ai,own=ci,hashes=[c.identity(a),c.identity(bb)],lengths=[len(a),len(bb)])
        # Keep each like-for-like comparison in the same batch.
        groups=[[k for k,v in env['arms'].items()if v['base']==key or (k.startswith('f')and c.units(m.rule['price'],v['plan'])==c.units(m.rule['price'],env['arms'][key+'_ls']['plan']))]for key in specs(m)]
        groups=[g if k!='strong'else [x for x in g if x.startswith('strong')]for k,g in zip(specs(m),groups)]
        assert len(set(sum(groups,[])))==len(sum(groups,[]))==len(pk)
        for g in groups:
            assert len(g)<=16
            answer(g,17,res)
        if j<4:
            for k in pk:answer([k],0,checks)
        c.write(d/f'i{j:04d}.json',dict(index=ix,src=r['src'],qids=b['qids'],answers=res,checks=checks,group=groups,elapsed=c.cuda()-t,peak=torch.cuda.max_memory_allocated()))
        print(j,ix,len(pk),round(c.cuda()-t,1),flush=True)
    return j+1
@torch.no_grad()
def run(job,tag,op,split='dev',src=None):
    d=Path(job);d.mkdir(exist_ok=False);m=e.Model(tag);torch.set_num_threads(1)
    if op=='write':n=packet_job(d,m,split)
    else:
        s=Path(src);env=c.read(s/'env.json')
        assert env['script']==c.digest(__file__)and env['key']==m.tag and env['split_name']==split
        cut=archive.strip(m)if op=='read'else []
        c.write(d/'env.json',dict(**c.stamp(m,__file__),split_name=split,source=c.digest(s/'env.json'),removed=cut,mode=op))
        n={'read':autonomous,'fixed':fixed}[op](d,m,split,s)
    print('completed',n,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
