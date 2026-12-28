"""Independent convolution/attention falsifier. Always runs the complete native LM including convolution states."""
from pathlib import Path
import sys,os,math,time,json
from transformers.modeling_outputs import BaseModelOutputWithPooling
import torch,transformers as tf,numpy as np
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from prior import digest,key_id
from engine import iterate,write
ORIG=ALL_ATTENTION_FUNCTIONS['sdpa']
DT=torch.bfloat16
NAME='LiquidAI__LFM3-VL-2B'
MP=Path('models')/NAME
G=[2,6,10,14,18,22];L=[4,8,12,16,20];T=sorted(G+L)
P={'global':[6,10,14,18],'left':[4,8,12,16],'right':[8,12,16,20],'last':T[-4:]}
def processor():
    opts=json.loads((MP/'processor_config.json').read_bytes())
    # The upstream config names earlier external AutoMap classes. Use the native 5.27.1 LFM3-VL mapping only.
    img={k:v for k,v in opts['image_processor'].items() if k not in ('auto_map','image_processor_type')}
    vid={k:v for k,v in opts['video_processor'].items() if k not in ('auto_map','video_processor_type')}
    ip=tf.Qwen2VLImageProcessor(**img)
    vp=tf.Qwen3VLVideoProcessor(**vid)
    tok=tf.AutoTokenizer.from_pretrained(MP,local_files_only=True,trust_remote_code=False)
    proc=tf.Lfm3VlProcessor(ip,tok,vp,chat_template=(MP/'chat_template.jinja').read_text())
    assert proc.image_token_id==125030
    proc.image_processor.size={'shortest_edge':32768,'longest_edge':128*32*32}
    return proc
def load():
    assert (MP/'verified.manifest').read_text().strip()==digest('catalog/'+NAME+'.json')
    proc=processor()
    net=tf.Lfm3VlForConditionalGeneration.from_pretrained(MP,local_files_only=True,dtype=DT,device_map={'':'cuda:0'},
        attn_implementation='sdpa',use_safetensors=True,use_kernels=False).eval().requires_grad_(False)
    types=net.config.text_config.layer_types
    assert [i for i,y in enumerate(types)if y=='full_attention']==G and [i for i,y in enumerate(types)if y=='sliding_attention']==L
    assert net.config.text_config.sliding_window==256
    net.identities={id(net.model.language_model.layers[i].self_attn):i for i in T}
    term=net.generation_config.eos_token_id
    net.stops=term if isinstance(term,list)else[term]
    print('loaded',tf.__version__,net.stops)
    return net,proc
def prepare(proc,r):
    tail='\nAnswer with the shortest answer supported by the document. Output only the answer.'if r['style']=='doc'else'\nAnswer the question using a single word or phrase.'
    chat=[dict(role='user',content=[dict(type='image'),dict(type='text',text=r['prompt']+tail)])]
    prompt=proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inp=proc(images=[r['image']],text=[prompt],return_tensors='pt')
    inputs={k:(v.to('cuda',DT) if v.is_floating_point() else v.cuda())for k,v in inp.items() if torch.is_tensor(v) and k in ('input_ids','pixel_values','attention_mask','image_grid_thw')}
    ids=inputs['input_ids'];idx=torch.where(ids[0]==125030)[0]
    assert 1<len(idx)<=144 and len(idx)==int(idx[-1]-idx[0]+1)
    assert ids.size(1)+24<256 and inputs['attention_mask'].all(),(ids.shape,idx.shape)
    return inputs,idx
class Ctrl:
    def __init__(self,net,idx,src,flags):
        self.net=net;self.idx=idx;self.cut=int(idx[-1])+1;self.actions=flags
        n=idx.numel();m=math.ceil(n/16)
        perm=idx[torch.as_tensor(np.random.default_rng(key_id(src)).permutation(n),device=idx.device)]
        self.remain=perm[:m];self.drop=perm[m:];self.shift=math.log(n/m)
        self.active={i:torch.tensor([i in ids for ids in flags],device='cuda')for i in T}
        self.count=0;self.valid=[]
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        i=self.net.identities.get(id(mod))
        if i is None:return ORIG(mod,q,k,v,attention_mask,**kw)
        self.count+=1
        n=q.size(2);B=len(q);total=k.size(2);start=max(self.cut-(total-n),0)
        assert total>=self.cut and n>=start
        if attention_mask is None:
            a=torch.arange(total,device=q.device)
            allowed=a[None,:]<=a[-n:,None]
            mat=torch.zeros(n,total,dtype=q.dtype,device=q.device).masked_fill_(~allowed,-torch.inf)[None,None].expand(B,-1,-1,-1)
        else:
            mat=attention_mask[:,:,:,:total]
            if mat.dtype==torch.bool:mat=torch.zeros_like(mat,dtype=q.dtype).masked_fill(~mat,-torch.inf)
        self.valid.append((mat[...,start:,:].index_select(-1,self.idx)==0).all())
        thin=mat.clone();thin[...,start:,self.drop]=-torch.inf;thin[...,start:,self.remain]=self.shift
        m=torch.where(self.active[i][:,None,None,None],thin,mat)
        kw.pop('is_causal',None)
        return ORIG(mod,q,k,v,m,is_causal=False,**kw)
class Trial:
    def __init__(self,net,proc,r):
        self.net=net;self.proc=proc;self.inp,self.idx=prepare(proc,r)
        self.ids=self.inp['input_ids'];self.src=r['source']
        f=net.model.get_image_features(self.inp['pixel_values'],self.inp['image_grid_thw'],return_dict=True)
        self.v=f.pooler_output
    def go(self,arms,teacher=None):
        B=len(arms)
        view=Ctrl(self.net,self.idx,self.src,list(arms.values()))
        ids=self.ids
        if teacher is not None:ids=torch.cat([ids,ids.new_tensor([teacher[:-1]])],1)
        x=ids.expand(B,-1);cache=None
        if torch.is_tensor(self.v):
            features=tuple(self.v)*B
        else:features=tuple(self.v)*B
        kwargs=dict(mm_encoder_outputs={'image':BaseModelOutputWithPooling(pooler_output=features)})
        eos=torch.tensor(self.net.stops,device='cuda')
        y=[];done=torch.zeros(B,device='cuda',dtype=torch.bool)
        ALL_ATTENTION_FUNCTIONS['sdpa']=view
        try:
            for j in range(24):
                logits_to_keep=len(teacher) if teacher is not None else 1
                res=self.net(input_ids=x,cache=cache,use_cache=True,return_dict=True,logits_to_keep=logits_to_keep,**kwargs)
                cache=res.cache;kwargs={}
                if not j:
                    z=res.logits.float().clone()
                    assert z.size(1)==logits_to_keep and torch.equal(z[0],z[-1])
                if teacher is not None:break
                x=res.logits[:,-1].argmax(-1,keepdim=True)
                y.append(x[:,0])
                done|=(x==eos[None]).any(1)
                if bool(done.all()):break
        finally:ALL_ATTENTION_FUNCTIONS['sdpa']=ORIG
        assert view.count==(j+1)*len(T) and bool(torch.stack(view.valid).all())
        if teacher is not None:
            lp=z.log_softmax(-1)
            return z[0],(lp[0].exp()*(lp[0]-lp)).sum(-1).clamp_min(0).tolist()
        answers={};predicted=None
        for name,row in zip(arms,torch.stack(y,1).tolist()):
            end=next((k for k,tok in enumerate(row)if tok in self.net.stops),len(row))
            answers[name]=dict(ids=row[:end],eos=end<len(row),text=self.proc.tokenizer.decode(row[:end],skip_special_tokens=True).strip())
            if name=='full':predicted=row[:min(4,end+1)]
        assert answers['full']==answers['duplicate']
        return z[0,0],answers,predicted
def report(net,proc,r,check):
    trial=Trial(net,proc,r)
    flags={'full':[],'thin':T}
    for k,ix in P.items():flags['drop_'+k]=ix;flags['keep_'+k]=sorted(set(T)-set(ix))
    flags.update(no_global=G,no_local=L,duplicate=[])
    z,answers,tok=trial.go(flags)
    if check:
        z2,y2,tok2=trial.go(flags);assert torch.equal(z,z2)and answers==y2 and tok==tok2
    ctrl=net(**trial.inp,use_cache=True,return_dict=True,logits_to_keep=1).logits[0,-1].float()
    first=int(ctrl.argmax()==z.argmax())
    kl=float((ctrl.softmax(-1)*(ctrl.log_softmax(-1)-z.log_softmax(-1))).sum())
    same=None
    if check:
        seq=net.generate(**trial.inp,do_sample=False,max_new_tokens=24,use_cache=True,num_beams=1,repetition_penalty=1.)
        ids=seq[0,trial.ids.shape[1]:].tolist()
        stop=next((k for k,t in enumerate(ids) if t in net.stops),len(ids))
        same=answers['full']['ids']==ids[:stop]
    arm={'full':[],**{str(k):[k]for k in T},'duplicate':[]}
    ref,l=trial.go(arm,tok)
    return dict(src=r['source'],qid=r['qid'],set=r['tag'],ix=r['ix'],n=trial.idx.numel(),length=trial.ids.size(1),
        native=first,kl=kl,seq=same,answers=answers,cost=dict(zip(arm,l)),teacher=ref.argmax(-1).tolist()==tok,dup=True)
@torch.inference_mode()
def main():
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False);net,proc=load();st=time.time()
    write(d/'env.json',dict(script=digest(__file__),argv=sys.argv,version=tf.__version__,torch=torch.__version__,tag='V',
       config=digest(MP/'config.json'),protocol=digest('第三架构预言.md'),types=net.config.text_config.layer_types,groups=P,full=G,local=L))
    j=0
    for label,n in [('dev',1),('pics',1),('doc',96),('chart',96)]:
        for r in iterate(label,0,n):
            result=report(net,proc,r,r['ix'] in (0,1,24,25,48,49,72,73))
            if label in ('dev','pics'):
                print('check',label,result['n'],result['length'],result['native'],result['seq'],result['kl'],flush=True)
                assert result['kl']<.2
                write(d/(label+'.json'),result);continue
            write(d/f'i{j:04d}.json',result);j+=1
            print(j,label,result['n'],result['native'],round(time.time()-st,1),flush=True)
    print('completed',j)
if __name__=='__main__':main()