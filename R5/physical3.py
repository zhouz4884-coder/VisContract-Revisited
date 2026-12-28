"""A question-blind builder and clean text-only reader for heterogeneous VLM families."""
import os,time,sys,math,hashlib,json,zipfile,io,torch,random
from pathlib import Path
import family4
import adapters3 as ad,store_format as fmt,rules
from adapters3 import b,t,a,sha,write
from transformers import AutoTokenizer
from PIL import Image
ROOT=Path(__file__).resolve().parent
SOURCES={'new':('../R4/docnew_confirm72.zip','../R4/new72.json','doc'),
         'txt':('../textvqa_confirm96.zip','../text96.json','text'),
         'small':('../vo27.zip','../two27.json','doc'),'chart':('chartqa_val128.zip','chart128.json','text')}
def prep(net,proc,im,q,style):
    name=net.name_r5;assert name!='pali'
    tail='\nAnswer with the shortest answer supported by the document. Output only the answer.' if style=='doc' else '\nAnswer the question using a single word or phrase.'
    if name=='phi':
        import internvl2_native as phi
        f=phi.inputs(proc.tokenizer,im,q+tail,max_num=6,device='cpu')
    else:
        chat=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q+tail)])]
        txt=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        extra=dict(crop_to_patches=True,max_patches=6) if name=='intern' else {}
        f=proc(text=[txt],images=[im],return_tensors='pt',**extra)
        if name!='gemma':f.pop('token_type_ids',None)
    marker=getattr(net.config,'image_token_id',None)
    if marker is None:marker=net.config.image_token_index
    ids=f['input_ids'];ix=torch.where(ids[0]==marker)[0]
    s=int(ix[0]);e=int(ix[-1])+1
    assert len(ix)==e-s
    cut=e+int(name in ('25','3'))
    if name=='gemma':assert ids.size(1)+32<1024
    return f,s,e,cut
def prefix(net,proc,im):
    f,s,e,cut=prep(net,proc,im,'','text')
    p={k:(v.to('cuda',b.DT) if v.is_floating_point() else v.cuda()) for k,v in f.items() if torch.is_tensor(v)}
    for k in ('input_ids','attention_mask','token_type_ids'):
        if k in p:p[k]=p[k][:,:cut].contiguous()
    if net.name_r5 in ('25','3'):
        pos=net.model.get_rope_index(input_ids=p['input_ids'],image_grid_thw=p['image_grid_thw'],attention_mask=p['attention_mask'])[0]
        p['position_ids']=pos;start=int(pos[0,0,-1])+1
    else:start=cut
    z=net.model(**p,use_cache=True,return_dict=True)
    cache=[(z.past_key_values[i][0],z.past_key_values[i][1]) for i in range(net.L)]
    assert all(k.size(2)==cut for k,v in cache)
    return cache,s,e,start,f,cut
def assign(name,idmap,layout,net,order,flat,N,seed):
    k=layout['k'];m=math.ceil(N/16)
    if name=='all':return [('all',None)]*net.L
    if name=='flat':return [('flat',order[:flat].sort().values)]*net.L
    chosen=sorted(layout['policies'][idmap])
    if name=='disjoint':
        assert k*m<=len(order)
        indices=order[:k*m].view(m,k)
        # Randomized rank pairing, deterministic by source image, not query or label.
        g=torch.Generator(device='cpu').manual_seed(int(seed[:12],16))
        mix=torch.rand((m,k),generator=g).argsort(dim=-1).to(indices.device)
        subsets=indices.gather(1,mix)
        assert subsets.unique().numel()==m*k
        views={j:(f'group{h}',subsets[:,h].sort().values) for h,j in enumerate(chosen)}
    else:views={j:('thin',order[:m].sort().values) for j in chosen}
    return [views.get(i//net.group,('all',None)) for i in range(net.L)]
class Replay:
    """Scoring control only. This view never leaves the writer."""
    def __init__(self,cache,s,e,start):
        self.s=s;self.n=e-s;self.pos=start;self.e=e;self.ns=[self.n]*len(cache);self.cache=cache
        self.prefix={(i,j):torch.cat([x[0,:,:s],x[0,:,e:]],1) for i,kk in enumerate(cache) for j,x in enumerate(kk)}
    def read(self,i):
        return tuple(q[0,:,self.s:self.e] for q in self.cache[i])
def create(net,proc,im,folder,layout,styles,src):
    origin=t.times()
    cache,s,e,start,tpl,cut=prefix(net,proc,im)
    t1=t.times()
    N=e-s;H,_,D=cache[0][0].shape[1:];k=layout['k']
    flat=fmt.width(N,H,D,net.L,net.group,k)
    m=math.ceil(N/16)
    targets=[m]
    if 'disjoint' in styles:targets.append(m*k)
    if 'flat' in styles:targets.append(flat)
    feature,eligible,_=a.feats(cache,s,e,torch.float32)
    assert max(targets)<=eligible.sum().item()
    order=a.block(feature,eligible,sorted(set(targets)))
    t2=t.times()
    out={};memo={};known={}
    for name in styles:
        key='weighted' if name=='disjoint' else name
        group=tuple(layout['policies'][key]) if key in layout['policies'] and name!='disjoint' else (name,)
        if group in known:
            target=known[group];out[name]=dict(**out[target],alias=target);continue
        known[group]=name
        plan=assign(name,key,layout,net,order,flat,N,src)
        out[name]=fmt.save(folder/(name+'.bin'),cache,s,e,start,plan,memo)
    if 'prefix' in out and 'weighted' in out:
        assert out['prefix']['bytes']==out['weighted']['bytes']
    if 'flat' in out:assert out['flat']['bytes']<=out['weighted']['bytes']
    t3=t.times()
    ctrl=Replay(cache,s,e,start)
    del cache,memo,order
    return dict(cost=out,N=N,s=s,e=e,pos=start,original_H=H,original_D=D,
                prefill_ms=(t1-origin)*1e3,all_selection_ms=(t2-t1)*1e3,all_serialization_ms=(t3-t2)*1e3),tpl,cut,ctrl
@torch.inference_mode()
def build(dest,model,cal,groups,styles):
    folder=Path(dest);folder.mkdir(exist_ok=False)
    cfg=Path(cal)/'choice.json';frozen=json.loads(cfg.read_text());layout=rules.allocation(frozen)
    net,proc=ad.load(model);assert net.name_r5!='pali' and net.G==layout['n']
    write(folder/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),fmt=sha(fmt.__file__),layout=layout,choice=sha(cfg),rules=sha(rules.__file__)))
    st=time.time();j=0;print('loaded',model)
    for group in groups.split(','):
        tag,lo,hi=group.split(':');archive,qf,style=SOURCES[tag]
        with zipfile.ZipFile(archive) as z:
            idx=json.loads(z.read('index.json'))
            rows=t.questions(qf)
            for ix in range(int(lo),int(hi)):
                raw=z.read(idx[ix]['id']+'.jpg');image_sha=hashlib.sha256(raw).hexdigest()
                assert rows[ix]['id']==idx[ix]['id'] and image_sha==idx[ix]['sha']
                im=Image.open(io.BytesIO(raw)).convert('RGB');d=folder/f'p{j:04d}';d.mkdir()
                before=t.times();mem=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
                summary,tpl,cut,ctrl=create(net,proc,im,d,layout,styles.split(','),image_sha)
                peak=torch.cuda.max_memory_allocated()-mem
                # The image has already been serialized. Tokenize evaluation questions only afterwards.
                qs=[]
                for u in rows[ix]['qs']:
                    f,s,e,idxcut=prep(net,proc,im,u['q'],style)
                    assert cut==idxcut and torch.equal(f['input_ids'][:,:cut],tpl['input_ids'][:,:cut])
                    assert torch.equal(f['pixel_values'],tpl['pixel_values'])
                    native=None
                    if os.getenv('R5_NATIVE_REF','0')=='1' or ix-int(lo)<2:
                        vals={k:(v.to('cuda',b.DT) if v.is_floating_point() else v.cuda()) for k,v in f.items() if torch.is_tensor(v)}
                        y=net.generate(**vals,max_new_tokens=24,do_sample=False,num_beams=1,repetition_penalty=1.,use_cache=True)
                        seq=y[0,vals['input_ids'].size(1):].tolist()
                        lim=next((v for v,h in enumerate(seq) if h in net.stop_r5),len(seq))
                        native=dict(ids=seq[:lim],end=lim<len(seq),text=proc.tokenizer.decode(seq[:lim],skip_special_tokens=True).strip())
                    replay=answer(net,proc,ctrl,f['input_ids'][:,cut:].cuda())[0]
                    qs.append(dict(replay=replay,qid=u['id'],tokens=f['input_ids'][0,cut:].tolist(),native=native))
                # Store BF16 results for scoring only outside of the reader inputs.
                del ctrl
                refs=[dict(qid=q['qid'],native=q.pop('native'),replay=q.pop('replay')) for q in qs]
                write(d/'reference.json',dict(rows=refs))
                record=dict(**summary,src=image_sha,tag=tag,ordinal=ix,peak_build=peak,questions=qs)
                write(d/'page.json',record);j+=1
                print(j,tag,ix,round(time.time()-st,2),summary['N'],flush=True)
    print('completed',j)
class Read:
    def __init__(self,p,net):
        self.p=p;self.pre=True;self.layers={};self.net=net
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=mod.layer_idx;p=self.p;n=p.ns[i];s=p.s;L=q.size(2)
        a,b=p.read(i)
        def make(y,u,side):
            z=p.prefix[i,side]
            return torch.cat([z[None,:,:s],y[None],z[None,:,s:],u],2)
        K=make(a,k,0);V=make(b,v,1)
        key=(n,L,K.size(2))
        if key not in self.layers:
            m=t.mk_mask(1,L,K.size(2),[])
            if n<p.n:m[:,:,:,s:s+n]=math.log(p.n/n)
            self.layers[key]=m
        return t.ORIG(mod,q,K,V,self.layers[key],**kw)
def answer(net,proc,p,inp):
    x=inp;pos=p.pos;ctl=Read(p,net)
    cache=t.DynamicCache();out=[]
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=ctl
    try:
        for j in range(24):
            pp=ad.position(net,pos,x.size(1),1)
            h=net.model.language_model(input_ids=x,position_ids=pp,past_key_values=cache,use_cache=True,return_dict=True)
            pos+=x.size(1)
            token=net.lm_head(h.last_hidden_state[:,-1,:]).float().argmax(-1).item()
            if j==0:
                assert cache.get_seq_length()==inp.size(1)
                tt=t.times()
            if token in net.stop_r5:break
            out.append(token);x=inp.new_tensor([[token]])
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
    return dict(ids=out,text=proc.tokenizer.decode(out,skip_special_tokens=True).strip(),eos=len(out)<24),tt
@torch.inference_mode()
def read(dest,model,source):
    folder=Path(dest);folder.mkdir(exist_ok=False);src=Path(source)
    old=json.loads((src/'env.json').read_text());assert model==old['name']
    net,proc=ad.load(model);assert hasattr(net.model,'vision_tower') or hasattr(net.model,'visual')
    for key in ('vision_tower','visual','multi_modal_projector'):
        if hasattr(net.model,key):delattr(net.model,key)
    torch.cuda.empty_cache()
    for key in ('vision_tower','visual','multi_modal_projector'):assert not hasattr(net.model,key)
    me=ad.identity(net)
    for key in ('adapter','codec','cfg','weights','engine','revision'):assert me[key]==old[key]
    assert sha(__file__)==old['script'] and sha(fmt.__file__)==old['fmt']
    write(folder/'env.json',dict(**me,argv=sys.argv,vision_removed=True,script=sha(__file__),fmt=sha(fmt.__file__),source=sha(src/'env.json')))
    st=time.time();paths=sorted(src.glob('p*/page.json'));print('loaded',len(paths))
    assert len(paths)==sum(int(it.split(':')[2])-int(it.split(':')[1]) for it in old['argv'][5].split(','))
    for j,path in enumerate(paths):
        z=json.loads(path.read_text());assert all(set(q)=={'qid','tokens'} for q in z['questions']);items=[dict(qid=q['qid'],output={}) for q in z['questions']]
        for block,entry in z['cost'].items():
            if 'alias' in entry:
                for row in items:row['output'][block]=row['output'][entry['alias']]
                continue
            f=path.parent/(block+'.bin');assert sha(f)==entry['sha']
            pg=fmt.File(f);assert pg.length==entry['bytes'] and pg.L==net.L
            assert list(pg.ns)==entry['counts'] and pg.pos==z['pos'] and pg.n==z['N']
            assert pg.H==net.config.text_config.num_key_value_heads and pg.s==z['s']
            for u,row in zip(z['questions'],items):
                ids=torch.tensor([u['tokens']],device='cuda')
                torch.cuda.reset_peak_memory_stats();m0=torch.cuda.memory_allocated()
                a0=t.times();ans,tt=answer(net,proc,pg,ids);end=t.times()
                delta=torch.cuda.max_memory_allocated()-m0
                if j==0:assert ans==answer(net,proc,pg,ids)[0]
                row['output'][block]=dict(**ans,ttft=(tt-a0)*1e3,ms=(end-a0)*1e3,peak_extra=delta)
            del pg
        res=dict(tag=z['tag'],index=z['ordinal'],src=z['src'],N=z['N'],cost=z['cost'],rows=items,pre_ms=z['prefill_ms'],rank_ms=z['all_selection_ms'])
        write(folder/f'i{j:04d}.json',res)
        print(j+1,round(time.time()-st,1),flush=True)
    print('completed',len(paths))
if __name__=='__main__':
    if sys.argv[1]=='write':build(*sys.argv[2:])
    elif sys.argv[1]=='read':read(*sys.argv[2:])
    else:raise ValueError(sys.argv[1])
