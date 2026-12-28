"""Build a reusable, question-independent physical bitstream. No inference on user text."""
import os,sys,io,json,zipfile,hashlib,time,math,platform,struct
from pathlib import Path
import torch, numpy as np
from PIL import Image
from importlib.metadata import version
from types import SimpleNamespace
D=Path(os.environ.get('DISK',Path(__file__).resolve().parents[2]))
MP=D/'VLAtest/baseline_matrix_v3/data/models/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5'
DT=torch.bfloat16
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,x):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1)+'\n');tmp.replace(p)
def env():
    return dict(revision=MP.name,torch=torch.__version__,gpu=torch.cuda.get_device_name(),uuid=str(torch.cuda.get_device_properties(0).uuid),cuda=torch.version.cuda,python=sys.version,
        versions={k:version(k) for k in ('transformers','pillow','numpy')},code=sha(__file__),cfg={p.name:sha(p) for p in MP.glob('*.json')},weights={p.name:p.stat().st_size for p in MP.glob('*.safetensors')},dtype=str(DT))
def nbytes(t):return int(t.numel()*t.element_size())
def pack_codes(x,b):
    assert x.dtype==torch.uint8 and x.shape[-1]%(8//b)==0
    t=x.reshape(*x.shape[:-1],-1,8//b)
    z=t[...,0].clone()
    for i in range(1,8//b):z.bitwise_or_(t[...,i]<<(i*b))
    return z.contiguous()
def unpack_codes(z,b):
    return torch.stack([(z>>(i*b))&((1<<b)-1) for i in range(8//b)],-1).flatten(-2)
def codec(x,b,g,key):
    # logical [H,N,128]. group K across adjacent tokens; V across channels.
    a=x.float().transpose(1,2) if key else x.float()
    q=a.shape[-1];pad=(-q)%g
    if pad:a=torch.cat((a,a[...,-1:].expand(*a.shape[:-1],pad)),dim=-1)
    a=a.reshape(*a.shape[:-1],-1,g)
    if b==1:
        flag=a>=a.mean(-1,keepdim=True)
        def center(mask):
            w=mask.sum(-1)
            return torch.where(w>0,(a*mask).sum(-1)/w.clamp_min(1),a.mean(-1))
        lo=center(~flag);hi=center(flag);step=hi-lo
        u=flag.to(torch.uint8)
    else:
        lo=a.amin(-1);step=(a.amax(-1)-lo)/((1<<b)-1)
        u=((a-lo[...,None])/step.clamp_min(1e-12)[...,None]).round().clamp_(0,(1<<b)-1).byte()
    u=u.flatten(-2)[...,:q]
    if key:u=u.transpose(1,2);lo=lo.transpose(1,2);step=step.transpose(1,2)
    meta=torch.stack((lo,step),dim=-1).half().contiguous()
    return pack_codes(u,b),meta,u
def expand(z,m,b,g,key,ids=None):
    if ids is not None:z=z.index_select(1,ids)
    y=unpack_codes(z,b).float()
    if key:
        q=torch.arange(y.shape[1],device=z.device) if ids is None else ids
        mm=m.index_select(1,q//g).float()
        return (mm[...,0]+y*mm[...,1]).to(DT)
    if ids is not None:m=m.index_select(1,ids)
    mm=m.float()
    return (mm[...,0,None]+y.unflatten(-1,(-1,g))*mm[...,1,None]).flatten(-2).to(DT)
def check_one(z,m,u,b,g,key,x):
    assert torch.equal(u,unpack_codes(z,b)) and torch.isfinite(m).all()
    fx=expand(z,m,b,g,key)
    a=torch.tensor([0,1,g-1,g,2*g-1,x.shape[1]-1],device=x.device)
    assert torch.equal(fx[:,a],expand(z,m,b,g,key,a))
    assert torch.isfinite(fx).all()
    return float(torch.linalg.vector_norm(x.float()-fx.float())/torch.linalg.vector_norm(x.float()))
def test():
    gen=torch.Generator().manual_seed(33)
    for b in (1,2,4):
        q=torch.arange(256,dtype=torch.uint8).reshape(2,128)
        assert torch.equal(pack_codes(unpack_codes(q,b),b),q)
        for g in (32,64,128):
            for k in (False,True):
                x=torch.randn((4,379,128),generator=gen).to(DT)
                x[1]=3
                z,m,u=codec(x,b,g,k)
                assert torch.equal(expand(z,m,b,g,k)[1],x[1])
                assert check_one(z,m,u,b,g,k,x)<(.75 if b==1 else .62 if b==2 else .17)
def model():
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    proc=AutoProcessor.from_pretrained(str(MP),local_files_only=True,max_pixels=3072*28*28)
    net=Qwen2_5_VLForConditionalGeneration.from_pretrained(str(MP),local_files_only=True,use_safetensors=True,
             dtype=DT,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    return net,proc
def prefix(net,proc,im):
    chat=[dict(role='user',content=[dict(type='image',image=im)])]
    text=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
    text=text.split('<|vision_end|>')[0]+'<|vision_end|>'
    d=proc(text=[text],images=[im],return_tensors='pt')
    f={k:(v.to('cuda',DT) if v.is_floating_point() else v.cuda()) for k,v in d.items() if k!='token_type_ids'}
    pos=net.model.get_rope_index(input_ids=f['input_ids'],image_grid_thw=f['image_grid_thw'],attention_mask=f.get('attention_mask'))[0]
    ix=torch.where(f['input_ids'][0]==net.config.image_token_id)[0]
    s,e=int(ix[0]),int(ix[-1])+1
    assert len(ix)==e-s and e+1==f['input_ids'].shape[-1]
    o=net.model(input_ids=f['input_ids'],pixel_values=f['pixel_values'],image_grid_thw=f['image_grid_thw'],position_ids=pos,use_cache=True)
    assert (pos[:,:,-1]==pos[0,0,-1]).all()
    return [(o.past_key_values[i][0],o.past_key_values[i][1]) for i in range(28)],s,e,int(pos[0,0,-1])+1
def persist(path,cache,order,s,e,start,b,g,debug):
    n=e-s;arrays=[];summary={};errs={}
    assert n<32767 and order.max()<n
    for i in range(2):
        masks=[];zs=[];ms=[];ts=[];er=[]
        for l,pair in enumerate(cache):
            v=pair[i][0]
            x=v[:,s:e,:]
            z,m,u=codec(x,b,g,i==0)
            if debug or l in (0,14):er.append(check_one(z,m,u,b,g,i==0,x))
            zs.append(z);ms.append(m);ts.append(torch.cat((v[:,:s],v[:,e:]),dim=1))
        for key,w in zip(('code','meta','outside'),(zs,ms,ts)):
            arr=torch.stack(w).contiguous().cpu()
            arrays.append(arr);summary['KV'[i]+'_'+key]=nbytes(arr)
            if key=='meta':assert torch.isfinite(arr).all()
        errs['KV'[i]]=float(np.mean(er))
    arrays.append(order.short().contiguous().cpu())
    summary['ids']=nbytes(arrays[-1])
    with path.open('xb') as fd:
        fd.write(struct.pack('<8i',871223,1,n,s,start,b,g,len(order)))
        for arr in arrays:fd.write(arr.view(torch.uint8).numpy().tobytes())
    total=path.stat().st_size
    assert total==sum(summary.values())+32
    return dict(bytes=total,parts=summary,n=n,full_ref_bytes=(n+s+1)*28*2*4*128*2,err=errs,sha=sha(path))
@torch.inference_mode()
def build():
    import v2_probe as a
    test();a.fixture()
    job=Path(sys.argv[1]);source=Path(sys.argv[2]);limit=int(sys.argv[3]);modes=[tuple(map(int,v.split('g'))) for v in sys.argv[4:]]
    job.mkdir(exist_ok=False)
    write(job/'env.json',dict(**env(),image_bundle_sha=sha(source),modes=modes))
    t=time.time();net,proc=model();print('loaded',time.time()-t,flush=True)
    with zipfile.ZipFile(source) as z:
        rows=json.loads(z.read('index.json'))[:limit]
        for i,row in enumerate(rows):
            raw=z.read(row['id']+'.jpg')
            assert hashlib.sha256(raw).hexdigest()==row['sha']
            im=Image.open(io.BytesIO(raw)).convert('RGB')
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            mem0=torch.cuda.memory_allocated();t0=time.perf_counter()
            cache,s,e,start=prefix(net,proc,im)
            n=e-s
            torch.cuda.synchronize();te=time.perf_counter()
            x,ok,scale=a.feats(cache,s,e,torch.float32)
            order=a.block(x,ok,[math.ceil(n*(1-.85)),math.ceil(n*.25)])
            torch.cuda.synchronize();ts=time.perf_counter()
            sizes={}
            for b,g in modes:
                tag=f'{b}g{g}'
                sizes[tag]=persist(job/f'{i:03d}_{tag}.bin',cache,order,s,e,start,b,g,i==0)
            meta=dict(index=i,source=row['id'],image_sha=row['sha'],n=n,s=s,start=start,order=order.tolist(),sizes=sizes,
                      prefill_ms=1e3*(te-t0),select_ms=1e3*(ts-te),peak_build_above_model=torch.cuda.max_memory_allocated()-mem0)
            write(job/f'{i:03d}.json',meta)
            del cache,x,ok,scale,order,im
            print(i+1,n,round(time.time()-t,1),flush=True)
    print('completed',len(rows),flush=True)
if __name__=='__main__':build()
