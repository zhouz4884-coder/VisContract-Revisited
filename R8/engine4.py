"""R6, image-after-suffix read interventions. No generated answers, labels or image features are transferred across models."""
import os,sys,math,time,json,hashlib,zipfile,io,inspect,platform
from pathlib import Path
from types import SimpleNamespace
import torch,transformers as tr,numpy as np
from PIL import Image
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as functions
from prior import digest,plan,key_id
SDPA=functions['sdpa']
def ORIG(mod,q,k,v,attention_mask=None,**kw):
    # Generalize the R6 query length 33 and 65 shape control to 32n+1. Evaluate the exact formula.
    if q.size(2)>1 and q.size(2)%32==1 and k.size(2)>q.size(2) and attention_mask is not None and getattr(mod.config,'model_type',None)=='gemma4_text':
        assert not kw.get('dropout',0) and not kw.get('is_causal',False) and not kw.get('softcap',None)
        B,H,T,D=q.shape
        h=k.size(1);g=H//h
        score=(q.float().reshape(B,h,g*T,D)@k.float().transpose(-1,-2)).reshape(B,H,T,k.size(2))*kw['scaling']
        mask=attention_mask
        if mask.dtype==torch.bool:score.masked_fill_(~mask,-torch.inf)
        else:score+=mask.float()
        a=score.softmax(-1).reshape(B,h,g*T,k.size(2))@v.float()
        return a.view(B,H,T,-1).transpose(1,2).contiguous().to(q.dtype),None
    return SDPA(mod,q,k,v,attention_mask,**kw)
DT=torch.bfloat16
SETS={'doc':('doc_test96','doc'),'chart':('chart_test96','chart'),
      'dev':('../R5/doc_ring96','doc'),'pics':('../R5/chart_fresh192','chart')}
def write(file,z):
    p=Path(file);assert not p.exists(),p
    s=p.with_suffix('.tmp');s.write_text(json.dumps(z,ensure_ascii=False,indent=1)+'\n',encoding='utf-8');s.rename(p)
def iterate(tag,lo,hi):
    stem,style=SETS[tag];rows=json.loads(Path(stem+'.json').read_bytes())
    with zipfile.ZipFile(stem+'.zip')as z:
        items=json.loads(z.read('index.json'))
        for i in range(lo,hi):
            q=rows[i];b=items[q['index']];blob=z.read(q['id']+'.jpg')
            assert b['id']==q['id'] and b['sha']==hashlib.sha256(blob).hexdigest() and len(q['qs'])==1
            yield dict(source=b['sha'],qid=q['qs'][0]['id'],prompt=q['qs'][0]['q'],image=Image.open(io.BytesIO(blob)).convert('RGB'),style=style,tag=tag,ix=i)
def metadata(key):
    cfg=plan(key)
    lock=json.loads(Path('predictions.json').read_bytes());assert lock['source']==digest('prior.py') and lock['protocol']==digest('protocol.md') and cfg==lock['methods'][key]
    return cfg
class Model:
    def __init__(self,key):
        self.tag=key;self.rule=c=metadata(key);self.L=c['n']
        mp=Path('models')/c['repo']
        if key=='G':mp=Path('gemma-3-4b-it')
        if key=='H':
            import internvl2_native as iv
            mp=Path(os.environ['DISK'])/'models'/'InternVL2-4B'
            net=iv.load(mp,device='cuda:0',attn='sdpa')
            proc=SimpleNamespace(tokenizer=iv.tokenizer())
        else:
            if key!='G':
                ref=Path('catalog')/(c['repo']+'.json')
                assert (mp/'verified.manifest').read_text().strip()==digest(ref)
                m=json.loads(ref.read_bytes())
                for f,s in m['files'].items():assert (mp/f).stat().st_size==s['Size']
            opts=dict(local_files_only=True,trust_remote_code=False)
            cls={'G':'Gemma3ForConditionalGeneration','A':'AyaVisionForConditionalGeneration',
                 'K':'CohereCompassForConditionalGeneration','N':'Gemma3nForConditionalGeneration','M':'Gemma3nForConditionalGeneration',
                 'E':'Gemma4ForConditionalGeneration','B':'Gemma4ForConditionalGeneration'}[key]
            proc=tr.AutoProcessor.from_pretrained(str(mp),**opts)
            if key=='K':proc.image_processor.size={'shortest_edge':65536,'longest_edge':768*1024}
            if key in 'BE':proc.image_processor.max_soft_tokens=280
            net=getattr(tr,cls).from_pretrained(str(mp),dtype=DT,device_map={'':'cuda:0'},attn_implementation=({'text_config':'sdpa','vision_config':'eager','audio_config':'eager'} if key in 'NM' else {'text_config':'sdpa','audio_config':'eager','vision_config':'sdpa'} if key in 'BE' else 'sdpa'),local_files_only=True,use_safetensors=True)
        net.eval().requires_grad_(False)
        self.net,self.proc=net,proc;self.tt=proc.tokenizer;self.lm=net.model.language_model
        self.layers={id(ly.self_attn):i for i,ly in enumerate(self.lm.layers)}
        config=net.config.text_config
        assert len(self.layers)==self.L
        self.kinds=list(getattr(config,'layer_types',None)or ['full_attention']*self.L)
        if key!='H':
            assert [i for i,k in enumerate(self.kinds)if k=='full_attention']==c['full'],self.kinds
            assert config.sliding_window==c['window']
        assert (getattr(config,'num_kv_shared_layers',None)or 0)==c['shared']
        assert config.num_key_value_heads==c['heads']
        eos=net.generation_config.eos_token_id
        self.ends=eos if type(eos)==list else [eos if eos!=None else self.tt.eos_token_id]
        self.marker=getattr(net.config,'image_token_id',getattr(net.config,'image_token_index',None))
        assert self.marker is not None
        self.env=dict(key=key,prior=c,device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,version=tr.__version__,py=platform.python_version(),
            config=digest(mp/'config.json') if (mp/'config.json').exists() else None,engine=digest(__file__),predictions=digest('predictions.json'),arch=config.model_type,layers=self.kinds,
            marker=self.marker,stop=self.ends,processor=proc.__class__.__name__,model=type(net).__name__,
            code={type(v).__name__:digest(inspect.getfile(type(v)))for v in (net,self.lm,self.lm.layers[0].self_attn)},
            weight_files={x.name:x.stat().st_size for x in mp.glob('*.safetensors')})
        print('loaded',self.env['model'],self.rule['full'],self.ends,flush=True)
    def prepare(self,r):
        q=r['prompt']+('\nAnswer with the shortest answer supported by the document. Output only the answer.'if r['style']=='doc'else '\nAnswer the question using a single word or phrase.')
        if self.tag=='H':
            import internvl2_native as iv
            f=iv.inputs(self.tt,r['image'],q,max_num=1,device='cpu')
        else:
            chat=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q)])]
            prompt=self.proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
            kw={'crop_to_patches':False} if self.tag=='A'else {}
            f=self.proc(text=[prompt],images=[r['image']],return_tensors='pt',**kw)
        args={k:v.to('cuda',DT)if v.is_floating_point()else v.cuda()for k,v in f.items()if torch.is_tensor(v)}
        if self.tag not in 'G':args.pop('token_type_ids',None)
        ids=args['input_ids'];idx=(ids[0]==self.marker).nonzero().view(-1)
        assert idx.numel()>0
        end=int(idx[-1])+1;assert end<ids.size(1) and (args['attention_mask']==1).all()
        if self.tag=='A':assert len(idx)==169,(idx.shape,ids.shape)
        if self.tag=='K':self.net.model.rope_deltas=None
        if self.rule['window']:assert ids.size(1)+24<self.rule['window'],(ids.size(1),len(idx))
        return args,idx,end
    def native(self,vals):
        out=self.net.generate(**vals,max_new_tokens=24,do_sample=False,num_beams=1,use_cache=True,repetition_penalty=1.)
        ids=out[0,vals['input_ids'].size(1):].tolist()
        return self.answer(ids)
    def answer(self,seq):
        n=next((i for i,v in enumerate(seq)if v in self.ends),len(seq))
        return dict(ids=seq[:n],eos=n<len(seq),text=self.tt.decode(seq[:n],skip_special_tokens=True).strip())
    def capture(self,r,check=False):
        v,idx,end=self.prepare(r)
        rec=Prefix(self,v,idx,end,r['source']);handle=self.lm.register_forward_pre_hook(rec.pos_hook,with_kwargs=True)
        functions['sdpa']=rec.catch
        try:
            y=self.net(**v,use_cache=True,return_dict=True,logits_to_keep=1)
            raw=y.logits[0,-1].float().clone();del y
        finally:
            handle.remove();functions['sdpa']=SDPA
        assert len(rec.blocks)==self.L,(len(rec.blocks),self.L)
        if check:
            again=self.net(**v,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
            assert torch.equal(raw,again)
        rec.native_score=raw
        return rec
class Prefix:
    def __init__(self,model,vals,idx,end,src):
        self.model=model;self.idx=idx;self.n=idx.numel();self.m=math.ceil(self.n/16);self.end=end;self.src=src
        self.suffix=vals['input_ids'][:,end:];self.start=end;self.length=vals['input_ids'].size(1)
        self.blocks=[];self.shapes=[];self.visible=[];self.seed=None;self.shared=[]
        self.position_rank=2
        self.reorder(0)
    def reorder(self,seed):
        self.seed=seed;ids=np.random.default_rng(key_id(self.src,seed)).permutation(self.n)
        self.keep=self.idx[torch.as_tensor(ids[:self.m],device='cuda')].sort().values
        self.lose=self.idx[torch.as_tensor(ids[self.m:],device='cuda')].sort().values
    def pos_hook(self,mod,args,kwargs):
        z=kwargs.get('position_ids')
        if z is not None:
            self.position_rank=z.ndim
            if z.ndim==3:
                z=z[-3:];self.start=int(z[0,0,self.end])
            else:self.start=int(z[0,self.end])
            assert (z[...,self.end:]==torch.arange(self.start,self.start+self.suffix.size(1),device='cuda')).all()
    def catch(self,mod,q,k,v,attention_mask=None,**kw):
        model=self.model;i=model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        assert i==len(self.blocks) and q.shape[2]==self.length and k.shape[2]==self.length,(i,q.shape,k.shape,self.length)
        assert k.shape==v.shape and k.size(1)==model.rule['heads'] and k.size(3)==model.rule['price'][model.rule['owner'][i]]//(4*k.size(1)),(i,k.shape,v.shape)
        if attention_mask is not None:
            a=attention_mask[...,self.end:,:self.length].index_select(-1,self.idx)
            if a.dtype==torch.bool:self.visible.append(a.all())
            else:self.visible.append((a==0).all())
        owner=model.rule['owner'][i]
        if owner==i:
            self.blocks.append((k[:,:,:self.end].contiguous().clone(),v[:,:,:self.end].contiguous().clone()))
        else:
            first=self.blocks[owner]
            self.shared.extend([(first[0]==k[:,:,:self.end]).all(),(first[1]==v[:,:,:self.end]).all()])
            self.blocks.append(first)
        self.shapes.append([k.size(1),k.size(3)])
        return ORIG(mod,q,k,v,attention_mask,**kw)
    def check(self):
        if self.visible:assert bool(torch.stack(self.visible).all())
        if self.shared:assert bool(torch.stack(self.shared).all())
    def positions(self,offset,n,batch):
        x=torch.arange(offset,offset+n,device='cuda')
        if self.position_rank==3:return x.view(1,1,-1).expand(3,batch,-1)
        return x.view(1,-1).expand(batch,-1)
class Read:
    def __init__(self,p,arms,comp=True,protect_marker=False):
        self.p=p;self.arms=arms;self.comp=comp;self.protect=protect_marker;self.seen=[]
        self.thin=torch.tensor([[i in arm for arm in arms] for i in range(p.model.L)],device='cuda',dtype=torch.bool)
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.p.model.layers.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        p=self.p;batch,H,n,D=q.shape
        assert k.size(2)==self.history+n and i==len(self.seen),(i,k.shape,self.history,n)
        self.seen.append(i)
        pk,pv=p.blocks[i]
        K=torch.cat((pk.expand(batch,-1,-1,-1),k),2);V=torch.cat((pv.expand(batch,-1,-1,-1),v),2)
        if i==0:
            full=torch.zeros(n,K.size(2),dtype=q.dtype,device=q.device)
            if n>1:full[:,-n:]=torch.full((n,n),-torch.inf,dtype=q.dtype,device=q.device).triu_(1)
            sparse=full.clone();h=1 if self.protect and self.history==0 else 0
            sparse[h:,p.lose]=-torch.inf
            if self.comp:sparse[h:,p.keep]=math.log(p.n/p.m)
            self.m=(full[None,None],sparse[None,None])
        m=torch.where(self.thin[i,:,None,None,None],self.m[1],self.m[0])
        kw.pop('is_causal',None)
        return ORIG(mod,q,K,V,m,is_causal=False,**kw)
    def forward(self,tokens,cache=None,history=0,last=1):
        self.history=history;self.seen=[]
        x=tokens.expand(len(self.arms),-1)
        pos=self.p.positions(self.p.start+history,x.size(1),len(self.arms))
        if cache is None:cache=tr.DynamicCache(config=self.p.model.net.config.text_config)
        functions['sdpa']=self
        try:
            result=self.p.model.net(input_ids=x,position_ids=pos,past_key_values=cache,use_cache=True,return_dict=True,logits_to_keep=last)
        finally:functions['sdpa']=SDPA
        assert len(self.seen)==self.p.model.L
        return result.logits[:,-last:].float(),result.past_key_values
    def generate(self):
        x=self.p.suffix;pos=0;cache=None;out=[]
        done=torch.zeros(len(self.arms),dtype=torch.bool,device='cuda')
        stop=torch.tensor(self.p.model.ends,device='cuda')
        for i in range(24):
            z,cache=self.forward(x,cache,pos)
            if not i:first=z[:,0].clone()
            pos+=x.size(1)
            x=z[:,0].argmax(-1,keepdim=True)
            out.append(x[:,0]);done|=(x==stop[None]).any(1)
            if done.all():break
        return first,[self.p.model.answer(row)for row in torch.stack(out,1).tolist()]
def kl(z):
    lp=z.float().log_softmax(-1)
    return (lp[0].exp()*(lp[0]-lp)).sum(-1).clamp_min(0)
def info(p):
    return dict(n=p.n,m=p.m,end=p.end,length=p.length,position=p.start,seed=p.seed,
            first=int(p.idx[0]),rank=p.position_rank,shared_controls=len(p.shared),visibility=len(p.visible))
@torch.inference_mode()
def smoke(job,tag):
    path=Path(job);path.mkdir(exist_ok=False);m=Model(tag)
    write(path/'env.json',m.env)
    for k,key in enumerate(('dev','pics')):
        r=next(iterate(key,0,1));p=m.capture(r,True);p.check()
        ctrl=Read(p,[[],m.rule['groups']['center'],[]])
        z,y=ctrl.generate()
        assert torch.equal(z[0],z[2])and y[0]==y[2]
        replay=Read(p,[[]]).forward(p.suffix)[0][0,-1]
        v=m.native(m.prepare(r)[0])
        rec=dict(**info(p),delta=float((p.native_score-replay).abs().max()),same=bool(p.native_score.argmax()==replay.argmax()),kl=float(kl(torch.stack([p.native_score,replay]))[1]),seq=v==y[0])
        print(key,rec,flush=True);write(path/f'i{k:04d}.json',rec)
    print('completed',tag)
if __name__=='__main__':smoke(*sys.argv[1:])