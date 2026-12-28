"""Compact native-order KV files. A file contains every layout-specific byte required by the decoder."""
import math,json,sys,time,hashlib,struct
from pathlib import Path
import torch,numpy as np
import engine4 as e, visual as v, position_plan as pp,bits,quant,batch8 as bt,dialog_io as dc
from engine4 import Model,digest,write,DT
def read_json(f):return json.loads(Path(f).read_bytes())
def price_env(tag):
    source=v.origin(tag);r=read_json(source);cal=Path('Dev'+tag)/'env.json'
    z=read_json(cal);assert z['fit']['origin']==digest(source)
    assert z['fit']['layouts']==bits.assign(r['prior'],r,z['fit']['cal'])
    assert z['quant']==digest(quant.__file__)and z['solver']==digest(bits.__file__)
    return r,z['fit']['layouts']
def configs(vv,N,pr,plans):
    rows,fee=pp.layouts(vv,pr['policy']['measures'],N)
    p=vv['price'];u=min(p)
    rows['read']=pp.solve(pr['policy']['measures']['read'],[x//u for x in p],(N+15)//16,N,fee//u)
    rows['full']=[N]*len(p)
    cfg={k:[[n,16,16]for n in rows[k]]for k in ['full','flat','last','back','cal','read']}
    cfg.update({'q'+k:[[N,a,b]for a,b in vv0] for k,vv0 in plans.items()})
    return cfg
def encode(p,order,layout,memo):
    m=p.model;v=m.rule;src=len(layout);s=p.end-p.n
    assert p.position_rank==2 and s==int(p.idx[0])and p.start==p.end
    head=[80512,1,m.L,src,s,p.n,p.start,p.position_rank]+v['owner']
    parts=[];charge=0
    for i,(n,kb,vb)in enumerate(layout):
        k,val=p.blocks[i];H,D=k.size(1),k.size(3);assert v['price'][i]==4*H*D
        assert 0<n<=p.n and (kb==vb==16 or (n==p.n and (kb,vb)in bits.OPTIONS))
        head.extend([H,D,n,kb,vb])
        for side,(x,b)in enumerate(((k,kb),(val,vb))):
            part=(i,side,n,b);common=(i,side,'prefix')
            if common not in memo:memo[common]=quant.pack(x[:,:,:s])
            if part not in memo:
                z=x[:,:,s:]
                if b==16:
                    ix=torch.tensor(sorted(order[:n]),dtype=torch.long,device=z.device)
                    memo[part]=quant.pack(z.index_select(2,ix))
                else:
                    sig=(i,side,'src')
                    if sig not in memo:memo[sig]=quant.prepare(z,i,side)
                    memo[part]=quant.encode(memo[sig],i,side,b,True)
            parts.extend([memo[common],memo[part]])
            expected=2*H*n*D if b==16 else quant.rate(D,H,n,b)
            assert len(memo[part])==expected
            charge+=expected
    blob=struct.pack('<'+str(len(head))+'i',*head)+b''.join(parts)
    assert len(blob)==4*len(head)+sum(v['price'])*s+charge
    return blob,charge
def parse(m,blob):
    v=m.rule;magic,ver,L,S,s,N,start,rank=struct.unpack_from('<8i',blob)
    assert (magic,ver,L,S,start,rank)==(80512,1,m.L,len(v['price']),s+N,2)
    assert list(struct.unpack_from('<'+str(L)+'i',blob,32))==v['owner']
    shapes=struct.unpack_from('<'+str(5*S)+'i',blob,32+4*L)
    pos=4*(8+L+5*S);pairs=[]
    def raw(size,h,w,d):
        nonlocal pos
        x=torch.frombuffer(bytearray(blob[pos:pos+size]),dtype=DT).reshape(1,h,w,d).cuda()
        pos+=size;return x
    for i in range(S):
        h,d,n,bk,bv=shapes[5*i:5*i+5]
        assert 4*h*d==v['price'][i] and 0<n<=N
        pair=[]
        for side,b in enumerate((bk,bv)):
            t=raw(2*h*d*s,h,s,d)
            if b==16:y=raw(2*h*d*n,h,n,d)
            else:
                assert b in range(2,7)and n==N
                size=quant.rate(d,h,n,b);y=quant.decode(blob[pos:pos+size],i,side,b,h,n,d,t.device);pos+=size
            pair.append(torch.cat((t,y),2))
        pairs.append(tuple(pair))
    assert len(blob)==pos
    return start,pairs
def replay(m,choices):
    start=choices[0][0];assert all(x[0]==start for x in choices)
    tables=[];bias=[]
    for i in range(len(m.rule['price'])):
        col=[pairs[i]for _,pairs in choices]
        width=max(a.size(2)for a,b in col)
        if len(col)==1:arr=col[0]
        else:arr=tuple(torch.cat([torch.nn.functional.pad(x[t],(0,0,0,width-x[t].size(2)))for x in col],0)for t in (0,1))
        pad=np.zeros((len(col),width),np.float32)
        for j,(a,b)in enumerate(col):pad[j,a.size(2):]=-np.inf
        tables.append(arr);bias.append(torch.tensor(pad,device='cuda',dtype=DT))
    return bt.Replay(m,tables,bias,start)
def emit(m,im,sha,pr,layouts,folder,verify):
    p,x,blank=v.capture(m,im,sha,'doc')
    order=pp.maxmin(pp.unitgram(x.cpu().numpy()))
    config=configs(m.rule,p.n,pr,layouts)
    stats={};memo={}
    for key,layout in config.items():
        blob,fee=encode(p,order,layout,memo);f=folder/(key+'.bin')
        with f.open('xb')as g:g.write(blob)
        stats[key]=dict(bytes=f.stat().st_size,charge=fee,sha=hashlib.sha256(blob).hexdigest())
        if verify:
            start,pairs=parse(m,blob);assert start==p.end
            s=p.end-p.n
            for i,(n,bk,bv)in enumerate(layout):
                for h,b in enumerate((bk,bv)):
                    got=pairs[i][h];orig=p.blocks[i][h]
                    assert torch.equal(got[:,:,:s],orig[:,:,:s])
                    y=orig[:,:,s:].index_select(2,torch.tensor(sorted(order[:n]),device=orig.device))if b==16 else quant.encode(memo[i,h,'src'],i,h,b)
                    assert torch.equal(got[:,:,s:],y)and torch.isfinite(got).all()
    assert len({u['bytes']for k,u in stats.items()if k.startswith('q')})==1
    assert len({u['bytes']for k,u in stats.items()if not k.startswith('q')and k!='full'})==1
    assert stats['qcredit']['bytes']<=stats['cal']['bytes']
    return stats,order,config,p,blank
def environment(m,stem):
    return dict(**m.env,script=digest(__file__),argv=sys.argv,stem=stem,dev=digest('Dev'+m.tag+'/env.json'),
       inputs={s:digest(s)for s in [stem+'.json',stem+'.zip','dialog_io.py','bits.py','quant.py','batch8.py','position_plan.py','visual.py','双问协议.md']})
@torch.inference_mode()
def build(job,key,stem='dialog96'):
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key);pr,pol=price_env(key)
    assert pr['prior']==m.rule
    write(d/'env.json',environment(m,stem));st=time.time()
    for j,sha,im,qs in dc.cases(stem):
        folder=d/f'p{j:04d}';folder.mkdir()
        stats,order,cfg,p,blank=emit(m,im,sha,pr,pol,folder,j==0)
        # No question is processed until all candidate files have been written.
        q1,q2=[q['q']for q in qs]
        f,end=dc.native(m,im,q1);assert end==p.end and torch.equal(blank['input_ids'][:,:end],f['input_ids'][:,:end])
        for k in ('pixel_values','image_position_ids'):
            if k in f:assert torch.equal(f[k],blank[k])
        first=f['input_ids'][0,end:].tolist();sep=dc.check(m,im,first,q1,q2)
        assert len(sep)in (1,2)
        native=None
        if j%12==0:
            y=m.native(f);u,t=dc.native(m,im,q1,y['text'],q2)
            assert t==end and u['input_ids'][0,t:].tolist()==dc.suffix(m,sep,q1,y['text'],q2)
            native=[y,m.native(u)]
        write(d/f'i{j:04d}.json',dict(index=j,src=sha,qids=[q['id']for q in qs],N=p.n,s=p.end-p.n,order=order,
                storage=stats,config=cfg,sep=sep,native=native,checked=j==0))
        del p,blank,f,im
        print(j+1,round(time.time()-st,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',j+1)
def strip(m):
    removed=[]
    for k in ('vision_tower','visual','audio_tower','multi_modal_projector'):
        if k in m.net.model._modules:delattr(m.net.model,k);removed.append(k)
    assert 'vision_tower'in removed
    torch.cuda.empty_cache()
    return removed
@torch.inference_mode()
def respond(job,key,stem='dialog96'):
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key);removed=strip(m);src=Path('Bank'+key)
    raw=read_json(src/'env.json');assert raw['script']==digest(__file__)and raw['engine']==m.env['engine']and raw['stem']==stem
    write(d/'env.json',dict(**m.env,script=digest(__file__),executor=digest('batch8.py'),chat=digest('dialog_io.py'),
          removed=removed,origin=digest(src/'env.json'),questions=digest(stem+'.json'),argv=sys.argv))
    start=time.time()
    for j,row in enumerate(read_json(stem+'.json')):
        folder=src/f'p{j:04d}';sep=read_json(src/f'i{j:04d}.json')['sep']
        qs=row['qs'];q1,q2=[q['q']for q in qs]
        first=dc.suffix(m,sep,q1);reset=dc.suffix(m,sep,q2)
        names=sorted(p.stem for p in folder.glob('*.bin'));assert len(names)==15
        data=[];storage={}
        for name in names:
            buf=(folder/(name+'.bin')).read_bytes()
            storage[name]=dict(bytes=len(buf),sha=hashlib.sha256(buf).hexdigest())
            data.append(parse(m,buf));del buf
        names+=['repeat'];data.append(data[names.index('qcredit')])
        ctl=replay(m,data)
        outputs={n:{}for n in names}
        def trial(label,seq):
            a,b=ctl.answer_rows(seq)
            assert torch.equal(a[names.index('qcredit')],a[-1])and b[names.index('qcredit')]==b[-1]
            for n,s,y in zip(names,seq,b):outputs[n][label]=dict(y=y,length=len(s))
            if j==0 and label=='own':
                a2,b2=ctl.answer_rows(seq);assert torch.equal(a,a2)and b==b2
        trial('first',[first]*len(names));trial('reset',[reset]*len(names))
        own=[dc.suffix(m,sep,q1,outputs[n]['first']['y']['text'],q2)for n in names]
        trial('own',own)
        fixed=own[names.index('full')]
        trial('fixed',[fixed]*len(names))
        same={}
        if j%12==0:
            for n in ['full','cal','qcredit','qu33']:
                pos=names.index(n);solo=replay(m,[data[pos]])
                u=solo.answer_rows([first])[1][0];s=dc.suffix(m,sep,q1,u['text'],q2)
                a=solo.answer_rows([s])[1][0]
                same[n]=[u,a]
        write(d/f'i{j:04d}.json',dict(index=j,src=row['sha'],qids=[q['id']for q in qs],storage=storage,answers=outputs,solo=same,repeat=True))
        del ctl,data
        print(j+1,round(time.time()-start,2),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',j+1)
if __name__=='__main__':
    job,key=sys.argv[1:];(build if job.startswith('Bank')else respond)(job,key)