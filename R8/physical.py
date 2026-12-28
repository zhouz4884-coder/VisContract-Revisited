"""Question-blind emission. All full visual state stays in the writer process. Native rotated rows are copied once per source."""
from pathlib import Path
import json,sys,math,time,hashlib,struct
import numpy as np,torch
from types import SimpleNamespace
import visual as v,engine4 as e,position_plan as pp
from engine4 import Model,Prefix,Read,write,digest,ORIG,DT
from tight_plan import solve
def policy(meta,meas,N,m):
    z,cost=pp.layouts(meta,meas,N);b=meta['price'];u=min(b)
    for k in ('writer','read'):z[k]=solve(meas[k],[x//u for x in b],m,N,cost//u)
    z.update(v.pairlayout(meta,N,m))
    opts={'div_'+k:('div',k,0)for k in ('flat','equal','last','prev','back','cal','writer','read')}
    for k in ('flat','last'):opts['det_'+k]=('det',k,0)
    for k in ('intact','swap'):opts['div_'+k]=('div',k,1)
    opts['ind_last']=('ind','last',1)
    return z,opts
def encode(p,table,ranks,choice,memo):
    kind,layout,comp=choice;t=p.model.rule
    s=int(p.idx[0]);assert p.end==s+p.n
    assert torch.equal(p.idx,torch.arange(s,p.end,device='cuda'))
    header=[77071,1,p.model.L,len(t['price']),s,p.n,p.start,p.position_rank,comp,16]+t['owner']
    data=[];charged=0
    for i,n in enumerate(table[layout]):
        a,b=p.blocks[i];H,D=a.size(1),a.size(3)
        assert 4*H*D==t['price'][i]and a.size(2)==p.end and n<=p.n
        header.extend([H,D,n]);charged+=4*H*D*n
        key=(kind if n<p.n else 'all',i,n)
        if key not in memo:
            ids=np.sort(v.chosen(p.src,p.n,i,kind,ranks,n))
            idx=torch.tensor(np.r_[np.arange(s),ids+s],device='cuda',dtype=torch.long)
            memo[key]=b''.join(h.index_select(2,idx).contiguous().cpu().view(torch.uint8).numpy().tobytes()for h in (a,b))
        data.append(memo[key])
    blob=struct.pack('<'+str(len(header))+'i',*header)+b''.join(data)
    assert len(blob)==charged+4*len(header)+s*sum(t['price'])
    return blob,charged
def emit(m,image,src,style,measure,folder):
    p,x,blank=v.capture(m,image,src,style)
    assert p.position_rank==2
    ranks=v.orders(p,x,full=False)
    z,opts=policy(m.rule,measure,p.n,p.m)
    memo={};stats={}
    for name,what in opts.items():
        blob,fee=encode(p,z,ranks,what,memo)
        path=folder/(name+'.bin')
        with path.open('xb')as f:f.write(blob)
        stats[name]={'sha':hashlib.sha256(blob).hexdigest(),'bytes':path.stat().st_size,'charged':fee}
    assert len({stats[k]['bytes']for k in stats if k not in ('div_intact','div_swap')})==1
    assert stats['div_intact']['bytes']==stats['div_swap']['bytes']
    return p,blank,ranks,z,opts,stats
def setup(m):
    return dict(**v.environment(m),physical=digest(__file__),data={a:digest(a)for a in ('doc_new96.json','doc_new96.zip')})
@torch.inference_mode()
def build(job,key):
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key)
    ref=json.loads(v.origin(key).read_bytes());assert ref['prior']==m.rule
    env=setup(m);write(d/'env.json',env)
    e.SETS['new']=('doc_new96','doc');st=time.time()
    for i,r in enumerate(e.iterate('new',0,96)):
        a=d/f'p{i:04d}';a.mkdir()
        p,blank,ranks,z,opts,stats=emit(m,r['image'],r['source'],r['style'],ref['policy']['measures'],a)
        q=v.bind(m,p,blank,r)
        write(a/'question.json',dict(tokens=p.suffix[0].tolist(),qid=r['qid']))
        act={'full':('div','full',0),**opts,'dup':opts['div_last']};z['full']=[p.n]*len(m.rule['price'])
        ctl=v.Mask(p,z,act,ranks)
        raw,y=ctl.generate()
        assert torch.equal(raw[list(act).index('div_last')],raw[-1]) and y[list(act).index('div_last')]==y[-1]
        native=m.native(q)if not i%12 else None
        write(d/f'i{i:04d}.json',dict(src=p.src,qid=r['qid'],index=i,inputs=e.info(p),rows=z,opts=opts,storage=stats,
             ordering=ranks,sim=dict(zip(act,y)),native=native,question=digest(a/'question.json')))
        del ctl,p,blank,q,raw
        print(i+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    assert i==95;print('completed',96)
def parse(m,blob):
    magic,ver,L,n,s,N,start,rank,comp,bits=struct.unpack_from('<10i',blob)
    assert (magic,ver,L,n,rank,bits)==(77071,1,m.L,len(m.rule['price']),2,16)and start==s+N
    assert list(struct.unpack_from('<'+str(L)+'i',blob,40))==m.rule['owner']
    shape=struct.unpack_from('<'+str(3*n)+'i',blob,40+L*4)
    off=4*(10+L+3*n);buf=torch.frombuffer(bytearray(blob),dtype=torch.uint8).cuda()
    assert buf.untyped_storage().nbytes()==len(blob)
    blocks=[]
    for i in range(n):
        H,D,k=shape[3*i:3*i+3];assert 4*H*D==m.rule['price'][i] and 0<k<=N
        size=(s+k)*2*H*D
        blocks.append(tuple(buf[off+j*size:off+(j+1)*size].view(DT).view(1,H,s+k,D)for j in (0,1)))
        off+=2*size
    assert off==len(blob)
    return (N,s,start,rank),blocks,comp
class Archive(Read):
    def __init__(self,m,items,tokens):
        one=items[0][0];assert all(x[0]==one for x in items)
        N,s,start,rank=one
        p=SimpleNamespace(model=m,start=start,end=s+N,n=N,s=s,position_rank=rank,suffix=tokens)
        p.positions=lambda *a:Prefix.positions(p,*a)
        super().__init__(p,[[]for _ in items])
        self.tables=[]
        # Padding is a batch workspace only. No omitted K/V are reconstructed.
        for i in range(len(m.rule['price'])):
            col=[x[1][i]for x in items]
            w=max(a.size(2)for a,b in col)
            if len(col)==1:k,vv=col[0]
            else:
                k,vv=[torch.cat([torch.nn.functional.pad(x[t],(0,0,0,w-x[t].size(2)))for x in col],0)for t in (0,1)]
            mm=np.zeros((len(col),w),np.float32)
            for j,(a,_) in enumerate(col):
                aend=a.size(2);mm[j,aend:]=-np.inf
                if items[j][2]:mm[j,s:aend]=math.log(N/(aend-s))
            self.tables.append((k,vv,torch.tensor(mm,dtype=DT,device='cuda')))
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        assert i==len(self.seen)and self.history+q.size(2)==k.size(2)
        self.seen.append(i);a,b,mask=self.tables[self.p.model.rule['owner'][i]]
        K=torch.cat((a,k),2);V=torch.cat((b,v),2);n=q.size(2)
        M=torch.zeros((q.size(0),1,n,K.size(2)),dtype=q.dtype,device=q.device)
        if n>1:M[:,:,:,-n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device=q.device).triu_(1)
        M[:,:,:,:a.size(2)]=mask[:,None,None,:]
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,M,is_causal=False,**kw)
@torch.inference_mode()
def evaluate(job,key):
    d=Path(job);d.mkdir(exist_ok=False);m=Model(key);src=Path('Build'+key)
    root=m.net.model
    gone=[]
    for s in ('visual','vision_tower','multi_modal_projector','audio_tower'):
        if s in root._modules:delattr(root,s);gone.append(s)
    assert 'vision_tower'in gone
    torch.cuda.empty_cache()
    env=json.loads((src/'env.json').read_bytes())
    assert env['physical']==digest(__file__) and m.env['engine']==env['engine']
    write(d/'env.json',dict(**m.env,physical=digest(__file__),argv=sys.argv,build=digest(src/'env.json'),removed=gone))
    st=time.time()
    for i in range(96):
        a=src/f'p{i:04d}';infile=a/'question.json'
        x=json.loads(infile.read_bytes());assert set(x)=={'tokens','qid'}
        tokens=torch.tensor([x['tokens']],device='cuda')
        names=sorted(b.stem for b in a.glob('*.bin'))
        assert len(names)==13
        out={};receipts={};packed=[];batchnames=[]
        for name in ('div_flat','div_last'):
            item=parse(m,(a/(name+'.bin')).read_bytes())
            handle=Archive(m,[item],tokens);z,y=handle.generate()
            if i==0:
                z2,y2=handle.generate();assert torch.equal(z,z2)and y==y2
                del z2,y2
            out[name]=y[0];del handle,item,z,y
        for name in names:
            blob=(a/(name+'.bin')).read_bytes()
            receipts[name]=dict(sha=hashlib.sha256(blob).hexdigest(),bytes=len(blob))
            item=parse(m,blob)
            packed.append(item);batchnames.append(name)
        del blob
        ctl=Archive(m,packed+[packed[0]],tokens)
        z,y=ctl.generate();assert torch.equal(z[0],z[-1])and y[0]==y[-1]
        write(d/f'i{i:04d}.json',dict(qid=x['qid'],question=digest(infile),storage=receipts,solo=out,batch=dict(zip(names,y[:-1])),duplicate=True))
        del packed,ctl,item
        print(i+1,round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20,flush=True)
    print('completed',96)
if __name__=='__main__':
    job,key=sys.argv[1:]
    (build if job.startswith('Build')else evaluate)(job,key)