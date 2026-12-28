"""Physical BF16 source-level exchange on withheld images with matched per-source costs.
No R6 labels in either process. No questions or captions passed to emit()."""
from pathlib import Path
import torch,json,time,struct,hashlib,zipfile,io,sys,math,os
from types import SimpleNamespace
import numpy as np
from PIL import Image
from engine4 import Model,Read,Prefix,write,info,digest,ORIG,DT
def support(m):
    f=Path('PriceFixB/env.json');meta=json.loads(f.read_bytes());assert meta['prior']==m.rule
    sel=meta['policy']['sets']
    opts=dict(structural=sel['structural'],exchange=[4,9,12,13],writer=sel['writer'],joint=sel['joint'])
    expect=dict(structural=[4,9,14],exchange=[4,9,12,13],writer=[4,8,9,12],joint=[9,12,13,14])
    assert opts==expect,opts
    assert {sum(m.rule['price'][h]for h in s)for s in opts.values()}=={6144}
    return opts,f
def sources():
    for label,arc,questions,count,style in [('doc','../R5/doc_phase96.zip','../R5/doc_phase96.json',96,'doc'),('text','../textvqa_confirm96.zip','../text96.json',48,'chart')]:
        rows=json.loads(Path(questions).read_bytes())
        with zipfile.ZipFile(arc)as f:
            refs=json.loads(f.read('index.json'))
            for i in range(count):
                q=rows[i];rec=refs[q['index']]
                content=f.read(q['id']+'.jpg')
                assert rec['id']==q['id'] and rec['sha']==hashlib.sha256(content).hexdigest()
                assert len(q['qs'])==(1 if label=='doc'else 2)
                yield dict(index=i,src=rec['sha'],kind=label,style=style,qs=q['qs'],image=Image.open(io.BytesIO(content)).convert('RGB'))
def encode(p,choice,path,memo):
    rule=p.model.rule;src=len(rule['price']);s=int(p.idx[0])
    assert p.end==s+p.n
    blocks=[];values=[];charged=0
    for i in range(src):
        keep=i in choice;L=p.n if keep else p.m
        K,V=p.blocks[i];d=K.size(3);H=K.size(1)
        assert 4*d*H==rule['price'][i]
        blocks.extend([H,d,L])
        if (i,keep)not in memo:
            idx=torch.cat([torch.arange(s,device='cuda'),p.keep])if not keep else None
            data=b''.join((t.index_select(2,idx)if not keep else t).contiguous().cpu().view(torch.uint8).numpy().tobytes()for t in (K,V))
            assert len(data)==4*(s+L)*d*H
            memo[i,keep]=data
        values.append(memo[i,keep]);charged+=L*4*H*d
    header=[926212,1,p.model.L,src,s,p.n,p.start,p.position_rank,p.m,16]+rule['owner']+blocks
    data=struct.pack('<'+str(len(header))+'i',*header)+b''.join(values)
    assert len(data)==4*len(header)+s*sum(rule['price'])+charged
    with path.open('xb')as f:f.write(data)
    assert path.stat().st_size==len(data)
    return dict(sha=hashlib.sha256(data).hexdigest(),bytes=len(data),header=4*len(header),charged=charged)
def emit(m,img,src,style,opts,path):
    blank=dict(image=img,source=src,style=style,prompt='')
    inputs,idx,cut=m.prepare(blank)
    p=m.capture(blank);p.check()
    memo={}
    data={k:encode(p,z,path/(k+'.bin'),memo) for k,z in opts.items()}
    assert len({x['bytes']for x in data.values()})==1
    return p,inputs,data
def diagnosis(m,p,seq):
    p.suffix=seq
    ref=m.rule['sources']['global'];i=ref[-1];owner=m.rule['owner']
    others=[n for n,s in enumerate(owner)if s==i and n!=i]
    allsteps=[i]+others
    # The four main contrasts also have full copies of the remaining sources.
    same=[n for n,s in enumerate(owner)if s not in ref]
    arms={'bf':[],'only_self':[i],'only_readers':others,'one_source':allsteps,'all_global_dense':same,
          'self_thin':sorted(same+[i]),'readers_thin':sorted(same+others),'all_thin':sorted(same+allsteps),'dup':[]}
    for j in others:arms['reader_'+str(j)]=[j]
    z,y=Read(p,list(arms.values())).generate()
    assert torch.equal(z[0],z[8])and y[0]==y[8]
    return dict(zip(arms,y))
@torch.inference_mode()
def build(job):
    d=Path(job);d.mkdir(exist_ok=False);m=Model('B');opts,cost=support(m);st=time.time()
    write(d/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,selection=opts,calibration=digest(cost),protocol=digest('源交换确认.md'),
       sources={f:digest(f)for f in ['../R5/doc_phase96.zip','../R5/doc_phase96.json','../textvqa_confirm96.zip','../text96.json']}))
    for j,row in enumerate(sources()):
        path=d/f'p{j:04d}';path.mkdir()
        p,empty,stats=emit(m,row['image'],row['src'],row['style'],opts,path)
        controls=[];qs=[]
        for u in row['qs']:
            f,idx,cut=m.prepare(dict(image=row['image'],style=row['style'],prompt=u['q']))
            assert cut==p.end and torch.equal(f['input_ids'][:,:cut],empty['input_ids'][:,:cut])
            assert torch.equal(f['pixel_values'],empty['pixel_values']) and torch.equal(f['image_position_ids'],empty['image_position_ids'])
            tokens=f['input_ids'][:,cut:]
            qs.append(dict(qid=u['id'],tokens=tokens[0].tolist()))
            native=m.native(f) if row['index']%12==0 else None
            controls.append(dict(qid=u['id'],native=native,diag=diagnosis(m,p,tokens)))
        write(path/'queries.json',qs)
        write(d/f'i{j:04d}.json',dict(src=row['src'],index=row['index'],set=row['kind'],N=p.n,m=p.m,s=int(p.idx[0]),
                   dense=p.end*sum(m.rule['price']),rows=controls,storage=stats))
        del p,empty
        print(j+1,row['kind'],round(time.time()-st,1),flush=True)
    assert j==143;print('completed',144)
class File(Read):
    def __init__(self,m,blob):
        data=bytearray(blob);magic,ver,L,unique,s,N,start,rank,sparse,bits=struct.unpack_from('<10i',data)
        assert (magic,ver,L,bits)==(926212,1,m.L,16)
        self.map=list(struct.unpack_from('<'+str(L)+'i',data,40))
        assert self.map==m.rule['owner']
        shape=struct.unpack_from('<'+str(3*unique)+'i',data,40+L*4)
        buf=torch.frombuffer(data,dtype=torch.uint8).cuda()
        assert len(data)==buf.untyped_storage().nbytes()
        off=4*(10+L+3*unique);self.state=[]
        for k in range(unique):
            H,D,n=shape[3*k:3*k+3]
            assert n in [N,sparse] and 4*H*D==m.rule['price'][k]
            size=H*D*(s+n)*2
            self.state.append(tuple(buf[off+l*size:off+(l+1)*size].view(DT).view(1,H,s+n,D)for l in [0,1]))
            off+=2*size
        assert off==len(blob)
        p=SimpleNamespace(model=m,start=start,end=s+N,n=N,s=s,m=sparse,position_rank=rank)
        p.positions=lambda *a:Prefix.positions(p,*a)
        super().__init__(p,[[]])
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(i)
        a,b=self.state[self.map[i]];K=torch.cat([a,k],2);V=torch.cat([b,v],2);n=q.size(2)
        mask=torch.zeros(1,1,n,K.size(2),dtype=q.dtype,device=q.device)
        if n>1:mask[:,:,:,-n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device=q.device).triu_(1)
        if a.size(2)<self.p.end:mask[...,self.p.s:a.size(2)]=math.log(self.p.n/self.p.m)
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,mask,is_causal=False,**kw)
@torch.inference_mode()
def read(job):
    d=Path(job);d.mkdir(exist_ok=False);src=Path('IssueB')
    old=json.loads((src/'env.json').read_bytes());m=Model('B')
    for k in ['visual','vision_tower','multi_modal_projector','audio_tower']:
        if k in m.net.model._modules:delattr(m.net.model,k)
    assert 'vision_tower'not in m.net.model._modules
    torch.cuda.empty_cache();st=time.time()
    assert old['script']==digest(__file__) and m.env['engine']==old['engine']
    write(d/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,origin=digest(src/'env.json'),vision_removed=True))
    for j in range(144):
        path=src/f'p{j:04d}';qs=json.loads((path/'queries.json').read_bytes())
        rows=[dict(qid=u['qid'],answers={})for u in qs]
        checks={}
        for name in old['selection']:
            blob=(path/(name+'.bin')).read_bytes()
            checks[name]=dict(sha=hashlib.sha256(blob).hexdigest(),bytes=len(blob))
            handle=File(m,blob);del blob
            for ans,u in zip(rows,qs):
                assert set(u)=={'qid','tokens'}
                handle.p.suffix=torch.tensor([u['tokens']],device='cuda')
                z,y=handle.generate();ans['answers'][name]=y[0]
                if j==0:
                    x,t=handle.generate();assert torch.equal(z,x)and y==t
            del handle
        write(d/f'i{j:04d}.json',dict(rows=rows,storage=checks))
        print(j+1,round(time.time()-st,1),flush=True)
    print('completed',144)
if __name__=='__main__':
    if sys.argv[1]=='build':build(sys.argv[2])
    else:read(sys.argv[2])