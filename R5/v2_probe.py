"""Question-time diagnosis on a TailKeep-style shared set. Numerical CUDA port, not MPS results.
Algorithm sources: gpavlid/TailKeep e42f32f (Apache-2.0), features.py, selection.py, metal.py.
Uses original code in probe_vision.py for matched suffix generation. No task answers here.
"""
import io,zipfile,sys,torch,json,math,os,time,hashlib,platform
from pathlib import Path
from PIL import Image
from importlib.metadata import version
try: import V00b_probe_vision as v
except ImportError: import probe_vision as v
F=torch.float32
suffix='\nAnswer with the shortest answer supported by the document. Output only the answer.'
def feats(cache,s,e,dtype):
    def visual(x):return x[0,:,s:e].to(dtype)
    energy=torch.zeros(e-s,device='cuda',dtype=dtype)
    for _,val in cache:
        power=visual(val).square().sum(-1)
        energy.add_((power/power.mean(-1,keepdim=True).clamp_min(1e-30)).mean(0))
    energy/=len(cache)
    ok=(energy>=torch.quantile(energy,.1))&(energy>0)
    x=visual(cache[-1][1])
    x=x/x.square().sum(-1).mean(-1).sqrt()[:,None,None].clamp_min(1e-12)
    w=x.transpose(0,1).flatten(1)*(energy*ok).sqrt()[:,None]
    sc=w.square().sum()/ok.sum()
    return w/sc.sqrt().clamp_min(1e-12),ok,sc
def block(feat,ok,stops):
    # Candidate pools of up to 4 times block size, local pivot updates followed by whole Gram conditioning.
    mat=feat@feat.T
    used=~ok.clone();n=int(ok.sum());order=[]
    for end in sorted(stops):
        while len(order)<end:
            sz=min(16,end-len(order))
            sel=mat.diagonal().masked_fill(used,-torch.inf).topk(min(4*sz,n-len(order))).indices.sort().values
            a=mat[sel[:,None],sel[None,:]]
            taken=torch.zeros_like(sel,dtype=torch.bool)
            picked=[]
            for j in range(sz):
                p=a.diagonal().masked_fill(taken,-torch.inf).argmax().reshape(1)
                col=a.index_select(1,p)
                a=a-col@col.T/(1+col.index_select(0,p).clamp_min(0))
                taken.index_fill_(0,p,True);picked.append(sel.index_select(0,p))
            ii=torch.cat(picked)
            cross=mat.index_select(1,ii);part=cross.index_select(0,ii)
            factor=torch.linalg.cholesky(.5*(part+part.T)+torch.eye(sz,dtype=mat.dtype,device=mat.device))
            y=torch.linalg.solve_triangular(factor,cross.T.contiguous(),upper=False)
            mat=mat-y.T@y;mat=(mat+mat.T)*.5
            used.index_fill_(0,ii,True);order+=picked
    z=torch.cat(order);assert z.unique().numel()==max(stops) and ok[z].all()
    return z
def fixture():
    # Independent scalar reference for small candidate pools spanning all eligible positions.
    for seed in range(4):
        z=torch.randn(29,7,dtype=torch.float64,generator=torch.Generator().manual_seed(seed+4107))
        h=z@z.T;used=[]
        for j in range(12):
            a=h.diag().clone();a[used]=-torch.inf;i=int(a.argmax());used.append(i)
            h-=torch.outer(h[:,i],h[:,i])/(1+h[i,i])
        obs=block(z.float().cuda(),torch.ones(29,dtype=torch.bool,device='cuda'),[12]).tolist()
        assert obs==used
def prefix(im,row):
    chat=[dict(role='user',content=[dict(type='image',image=im),dict(type='text',text=row['q']+suffix)])]
    prompt=v.proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
    def conv(txt):
        f=v.proc(text=[txt],images=[im],return_tensors='pt')
        return {k:(x.to('cuda',v.dt) if x.is_floating_point() else x.cuda()) for k,x in f.items() if k!='token_type_ids'}
    pre=conv(prompt.split('<|vision_end|>')[0]+'<|vision_end|>')
    f=conv(prompt)
    m=pre['input_ids'].shape[1]
    assert torch.equal(f['input_ids'][:,:m],pre['input_ids']) and torch.equal(f['pixel_values'],pre['pixel_values'])
    def pos(x):return v.net.model.get_rope_index(input_ids=x['input_ids'],image_grid_thw=x['image_grid_thw'],attention_mask=x.get('attention_mask'))[0]
    p=pos(f);p0=pos(pre)
    assert torch.equal(p[:,:,:m],p0)
    z=torch.where(pre['input_ids'][0]==v.net.config.image_token_id)[0]
    s=int(z[0]);e=int(z[-1])+1
    assert e+1==m and 1500<len(z)<=3072 and len(z)==e-s
    return f,p,s,e,v.image_cache(pre,p0,m)
def gather(cache,table,s,e):
    ids=torch.stack([a.sort(-1).values+s for a in table.values()])
    assert (ids.diff(dim=-1)>0).all() and ids.min()>=s and ids.max()<e
    a=ids.shape[0]
    def one(x,l):
        rows=x.expand(a,-1,-1,-1)
        return torch.cat((rows[:,:,:s],rows.gather(2,ids[:,l,:,:,None].expand(-1,-1,-1,x.shape[-1])),rows[:,:,e:]),2)
    return [(one(k,l),one(w,l)) for l,(k,w) in enumerate(cache)]
def ask(xs,p,cache,arms,s,B,length,check=False):
    return v.encode_batch(xs,p,cache,arms,B+1,s,s+B+1,length,False,check)
def probe(xs,p,cache,base,s,e,b,arm,audit=False):
    # Collect only the current suffix queries. Compute diagnostic scores using original visual K, never dropped V.
    scores={};L=xs.shape[-1]
    def observe(mod,q,k,val,attention_mask=None,*a,**kw):
        out=v.original(mod,q,k,val,attention_mask,*a,**kw)
        if q.shape[2]==L:
            A=k.shape[1];Q=q.shape[1]
            assert q.shape[0]==1 and k.shape[-2]==s+b+1+L
            key=torch.cat((base[mod.layer_idx][0],k[:,:,-L:]),2)[0].float()
            score=(q.float().reshape(A,Q//A,L,-1)@key[:,None].transpose(-1,-2))*kw.get('scaling',q.shape[-1]**-.5)
            score[...,-L:]+=attention_mask[...,-L:].float()
            scores[mod.layer_idx]=score.softmax(-1)[...,s:e].mean((1,2))
        return out
    v.ALL_ATTENTION_FUNCTIONS['sdpa']=observe
    try:ans,_,logit=ask(xs,p,cache,[arm],s,b,v.args.tokens)
    finally:v.ALL_ATTENTION_FUNCTIONS['sdpa']=v.observe
    if audit:
        ctl,_,ref=ask(xs,p,cache,[arm],s,b,v.args.tokens,True)
        assert ctl==ans and torch.equal(ref,logit)
    assert len(scores)==v.LAY
    sc=torch.stack([scores[i] for i in range(v.LAY)]);assert torch.isfinite(sc).all()
    return ans,v.rank(sc,5)
def variants(parent,g,h,d,seed):
    l,a,n=g.shape;b=parent.shape[-1]
    inside=torch.zeros_like(g,dtype=torch.bool).scatter_(-1,parent,True)
    def sets(score):
        kept=parent.gather(-1,v.index(score.gather(-1,parent)))[...,:b-d]
        new=v.index(score.masked_fill(inside,-torch.inf))[...,:d]
        return kept,new,torch.cat([kept,new],-1)
    keep,new,thin=sets(g);_,_,full=sets(h)
    shared=sets(g.mean((0,1),keepdim=True).expand_as(g))[2]
    assert torch.equal(shared,shared[:1,:1].expand_as(shared))
    random=torch.rand(g.shape,generator=torch.Generator(device='cuda').manual_seed(seed),device='cuda')
    r=v.index(random.masked_fill(inside,-torch.inf))[...,:d]
    tbl={'repeat':parent,'thin':thin,'random':torch.cat((keep,r),-1),'shared':shared,
         'fresh':v.index(g)[...,:b],'informed':full,'informed_fresh':v.index(h)[...,:b]}
    aux={}
    for name,ids in tbl.items():
        c=~inside.gather(-1,ids)
        if name in ('thin','random','shared','informed'):assert (c.sum(-1)==d).all()
        aux[name]=dict(replaced=c.float().sum(-1).mean().item(),union_new=int(ids[c].unique().numel()))
    return tbl,aux
def one(archive,row,i):
    raw=archive.read(row['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==row['sha']
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    f,p,s,e,base=prefix(im,row);n=e-s
    count=[math.ceil(n*(1-a)) for a in (.85,.75)]
    b=count[-1];d=max(1,b//16)
    x,ok,scale=feats(base,s,e,F)
    _,ok2,scale2=feats(base,s,e,torch.float64)
    assert torch.equal(ok,ok2)
    torch.testing.assert_close(scale.double(),scale2,rtol=1e-5,atol=1e-5)
    order=block(x,ok,count)
    if i<2:assert torch.equal(order,block(x,ok,count))
    old=order.reshape(1,1,b).expand(v.LAY,base[0][0].shape[1],-1)
    parent=gather(base,{'base':old},s,e)
    q=f['input_ids'][:,e+1:];pos=p[:,:,e+1:]
    ans,g=probe(q,pos,parent,base,s,e,b,'parent',i<2)
    golden,h=probe(q,pos,base,base,s,e,n,'full',i<2)
    ans.update(golden)
    tbl,stats=variants(old,g,h,d,20261227+i)
    batch=gather(base,tbl,s,e)
    outs,_,_=ask(q,pos,batch,list(tbl),s,b,v.args.tokens,i==0)
    ans.update(outs)
    meta=dict(parent_batch_equal=ans['parent']==ans['repeat'])
    if i<4:
        meta['native_ids']=v.native_check(f);meta['native_full']=meta['native_ids']==ans['full']['ids']
    return dict(key=row['id'],img=row['sha'],B=b,N=n,d=d,stats=stats,control=meta,order=order.tolist(),preds=ans)
@torch.inference_mode()
def main():
    from types import SimpleNamespace
    o=Path(sys.argv[1]);o.mkdir(exist_ok=False)
    ns=int(sys.argv[2]);t=time.time()
    d=v.D/'VLAtest/baseline_matrix_v3/data/models/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5'
    model=dict(revision=d.name,src=v.sha(__file__),shared_src=v.sha(v.__file__),raw=v.sha('vo32.zip'),
               python=sys.version,platform=platform.platform(),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
               gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),pkgs={k:version(k) for k in ('torch','transformers','pillow','numpy')},
               n=ns,dtype=str(v.dt),budget=.25,block=16,configs={f.name:v.sha(f) for f in d.glob('*.json')},weights={f.name:f.stat().st_size for f in d.glob('*.safetensors')})
    v.write(o/'env.json',model)
    torch.manual_seed(20261227);fixture()
    v.proc=v.AutoProcessor.from_pretrained(str(d),local_files_only=True,max_pixels=3072*28*28)
    v.net=v.Qwen2_5_VLForConditionalGeneration.from_pretrained(str(d),local_files_only=True,use_safetensors=True,
             dtype=v.dt,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    v.args=SimpleNamespace(tokens=24)
    v.lm=v.net.model.language_model;v.LAY=len(v.lm.layers);v.stop=v.net.generation_config.eos_token_id
    if isinstance(v.stop,int):v.stop=[v.stop]
    v.eos=torch.tensor(v.stop,device='cuda');v.ALL_ATTENTION_FUNCTIONS['sdpa']=v.observe
    print('loaded',round(time.time()-t,1),flush=True)
    with zipfile.ZipFile('vo32.zip') as ar:
        rows=json.loads(ar.read('index.json'))
        for i,row in enumerate(rows[:ns]):
            z=one(ar,row,i);v.write(o/f'i{i:04d}.json',z)
            print(i+1,round(time.time()-t,1),z['N'],z['control']['parent_batch_equal'],z['control'].get('native_full'),round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)
    print('completed',ns,flush=True)
if __name__=='__main__':main()
