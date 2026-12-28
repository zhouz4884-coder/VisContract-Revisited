"""R6. BF16 image prefix file: zero visual rows for all local KV sources. Writer, reader and diagnostic controls."""
from pathlib import Path
from types import SimpleNamespace
import os,sys,time,json,hashlib,struct,math,numpy as np,torch
import engine as e
from engine import Model,Read,write,digest,ORIG,info
def make_archive(net,im,style,src,path):
    # The builder accepts no question and cannot use the future query to choose a support.
    empty=dict(image=im,style=style,prompt='',source=src)
    blank,ix,cut=net.prepare(empty)
    pre=net.capture(empty);pre.check()
    assert torch.equal(ix,pre.idx) and pre.end==cut
    keep=torch.ones(cut,dtype=torch.bool,device='cuda');keep[ix]=False
    non=torch.where(keep)[0]
    rule=net.rule;rows=[];layout=[];n=pre.n
    for i in range(len(rule['price'])):
        k,v=pre.blocks[i]
        if i not in rule['sources']['global']:
            k=k.index_select(2,non);v=v.index_select(2,non)
        h,L,d=k.shape[1:]
        assert v.shape==k.shape and v.dtype==k.dtype==e.DT
        assert 4*h*d==rule['price'][i]
        rows.extend([k,v]);layout.append((h,L,d))
    card=[64306,1,net.L,len(layout),n,cut,pre.start,pre.position_rank]+rule['owner']+[x for row in layout for x in row]
    hdr=struct.pack('<'+str(len(card))+'i',*card)
    chk=hashlib.sha256();sz=0
    with path.open('xb')as f:
        f.write(hdr);chk.update(hdr)
        for row in rows:
            raw=row.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            assert len(raw)==row.numel()*row.element_size()
            f.write(raw);chk.update(raw);sz+=len(raw)
    dense=cut*sum(rule['price']);fixed=(cut-n)*sum(rule['price']);vis=n*rule['bill']['global']
    assert sz==fixed+vis and path.stat().st_size==len(hdr)+sz
    return dict(sha=chk.hexdigest(),dense=dense,common=fixed,bytes=sz+len(hdr),vision=vis,header=len(hdr),N=n,cut=cut),pre,blank
class Mask(Read):
    def __init__(self,p,keep):
        self.keys=list(keep);self.policy=keep
        super().__init__(p,[[]]*len(self.keys))
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        idx=self.p.model.layers.get(id(mod))
        if idx is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(idx);p=self.p;batch,H,n,D=q.shape
        assert k.size(2)==self.history+n
        pk,pv=p.blocks[idx]
        K=torch.cat([pk.expand(batch,-1,-1,-1),k],2);V=torch.cat([pv.expand(batch,-1,-1,-1),v],2)
        src=p.model.rule['owner'][idx]
        if idx==0:self.masks={}
        if src not in self.masks:
            M=torch.zeros(batch,1,n,K.size(2),dtype=q.dtype,device='cuda')
            if n>1:M[:,:,:,-n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device='cuda').triu_(1)
            for b,key in enumerate(self.keys):
                if src not in self.policy[key]:
                    if key in ['thin','uncorrected']:
                        M[b,:,:,p.lose]=-torch.inf
                        if key=='thin':M[b,:,:,p.keep]=math.log(p.n/p.m)
                    else:M[b,:,:,p.idx]=-torch.inf
            self.masks[src]=M
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,self.masks[src],is_causal=False,**kw)
def locate(job,m):
    choice=Path('Price'+m.tag)/'env.json'
    a=json.loads(choice.read_bytes());rule=m.rule;S=rule['sources']['global']
    methods=dict(full=list(range(len(rule['price']))),globalOnly=S,thin=S,uncorrected=S,local=rule['sources']['equal_cost'],
            joint=a['policy']['sets']['joint'],mass=a['policy']['sets']['mass'],blind=[],repeat=S)
    assert all(sum(rule['price'][i] for i in methods[k])==rule['bill']['global'] for k in ['globalOnly','joint','mass','local'])
    return methods,choice
@torch.inference_mode()
def build(job,tag):
    path=Path(job);path.mkdir(exist_ok=False);m=Model(tag);policy,sel=locate(job,m)
    write(path/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,policy=policy,calibrator=digest(sel)))
    st=time.time();j=0
    for dataset in ['doc','chart']:
        for r in e.iterate(dataset,0,96):
            dest=path/f'p{j:04d}';dest.mkdir()
            stats,p,blank=make_archive(m,r['image'],r['style'],r['source'],dest/'image.bin')
            real,ix,cut=m.prepare(r)
            assert cut==p.end and torch.equal(ix,p.idx) and torch.equal(real['input_ids'][:,:cut],blank['input_ids'][:,:cut])
            for name in ['pixel_values','image_grid_thw','image_sizes','image_position_ids']:
                if name in real:assert torch.equal(real[name],blank[name])
            p.suffix=real['input_ids'][:,cut:]
            assert not m.rule['window'] or cut+p.suffix.size(1)+24<m.rule['window']
            write(dest/'tokens.json',dict(tokens=p.suffix[0].tolist(),qid=r['qid']))
            if r['ix']in(0,1,12,13):
                alt=m.capture(r);alt.check()
                assert p.start==alt.start and p.position_rank==alt.position_rank
                stats['kv_drift']=max(float((u-v).abs().max())for x,y in zip(p.blocks,alt.blocks)for u,v in zip(x,y))
                stats['native']=m.native(real)
                del alt
            z,y=Mask(p,policy).generate()
            assert torch.equal(z[1],z[-1]) and y[1]==y[-1]
            if r['ix']==0:
                z0,y0=Mask(p,policy).generate();assert torch.equal(z0,z) and y0==y
            v=dict(set=dataset,index=r['ix'],qid=r['qid'],src=r['source'],file=stats,answers=dict(zip(policy,y)),dup=True)
            write(path/f'i{j:04d}.json',v);del p,real,blank
            j+=1;print(j,dataset,stats['bytes'],round(time.time()-st,1),flush=True)
    print('completed',j)
class FileRead(Read):
    def __init__(self,m,file,tokens):
        blob=bytearray(file.read_bytes());magic,version,L,count,N,cut,start,rank=struct.unpack_from('<8i',blob)
        assert (magic,version,L,count)==(64306,1,m.L,len(m.rule['price']))
        owners=list(struct.unpack_from('<'+str(L)+'i',blob,32));assert owners==m.rule['owner']
        raw=struct.unpack_from('<'+str(3*count)+'i',blob,32+4*L)
        buf=torch.frombuffer(blob,dtype=torch.uint8).cuda()
        assert buf.untyped_storage().nbytes()==file.stat().st_size
        pos=(8+L+3*count)*4
        self.data=[]
        for src in range(count):
            h,n,d=raw[3*src:3*(src+1)]
            assert n==(cut if src in m.rule['sources']['global'] else cut-N)
            assert 4*h*d==m.rule['price'][src]
            size=h*n*d*2
            self.data.append(tuple(buf[pos+u*size:pos+(u+1)*size].view(e.DT).view(1,h,n,d)for u in range(2)))
            pos+=2*size
        assert pos==buf.numel()
        p=SimpleNamespace(model=m,start=start,end=cut,position_rank=rank,suffix=torch.tensor([tokens],device='cuda'))
        p.positions=lambda *a:e.Prefix.positions(p,*a)
        super().__init__(p,[[]])
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        idx=self.p.model.layers.get(id(mod))
        if idx is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.seen.append(idx);a,b=self.data[self.p.model.rule['owner'][idx]]
        K=torch.cat([a,k],2);V=torch.cat([b,v],2);n=q.size(2)
        M=torch.zeros(1,1,n,K.size(2),device=q.device,dtype=q.dtype)
        if n>1:M[:,:,:,-n:]=torch.full((n,n),-torch.inf,device=q.device,dtype=q.dtype).triu_(1)
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,M,is_causal=False,**kw)
@torch.inference_mode()
def read(job,tag):
    d=Path(job);d.mkdir(exist_ok=False);src=Path('Store'+tag)
    env=json.loads((src/'env.json').read_bytes())
    m=Model(tag)
    for key in ('config','engine','code','arch','weight_files','prior'):assert m.env[key]==env[key]
    assert env['script']==digest(__file__)
    for key in ['vision_tower','visual','vision_model','multi_modal_projector']:
        if key in m.net.model._modules:delattr(m.net.model,key)
    assert all(key not in m.net.model._modules for key in ['vision_tower','visual','vision_model'])
    torch.cuda.empty_cache()
    write(d/'env.json',dict(**m.env,script=digest(__file__),argv=sys.argv,origin=digest(src/'env.json'),vision_removed=True))
    st=time.time()
    for j in range(192):
        page=src/f'p{j:04d}';q=json.loads((page/'tokens.json').read_bytes());assert set(q)=={'qid','tokens'}
        file=page/'image.bin';h=digest(file);control=FileRead(m,file,q['tokens'])
        z,y=control.generate()
        if j in (0,96):
            a,b=control.generate();assert torch.equal(z,a)and b==y
        write(d/f'i{j:04d}.json',dict(qid=q['qid'],answer=y[0],sha=h,bytes=file.stat().st_size))
        del z,control
        print(j+1,round(time.time()-st,1),flush=True)
    print('completed',192)
if __name__=='__main__':
    dispatch={'build':build,'read':read}
    dispatch[sys.argv[1]](*sys.argv[2:])