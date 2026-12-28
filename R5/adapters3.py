"""Prefixes for the R5 controlled experiment. Inputs are local public datasets only."""
import sys,json,zipfile,os,math,time,hashlib,io
from pathlib import Path
import torch
import bank as b, thinstore as t, v2_probe as a,center
from bank import DT,write,sha
from transformers import AutoProcessor,LlavaNextForConditionalGeneration,InternVLForConditionalGeneration,PaliGemmaForConditionalGeneration
base=Path(os.environ['DISK'])
MP25=b.MP
assets={'llava':('llava-v1.6-vicuna-7b-hf',LlavaNextForConditionalGeneration),
        'intern':('InternVL3-8B-hf',InternVLForConditionalGeneration),
        'pali':('paligemma-3b-mix-448',PaliGemmaForConditionalGeneration)}
sets={'chart':('chartqa_val128.zip','chart128.json','text'),'cal':('../vo32.zip','../two32.json','doc'),'doc':('../vo27.zip','../two27.json','doc'),
      'text':('../textvqa_dev48.zip','../text48.json','text'),
      'info':('../R4/info_dev48.zip','../R4/info48.json','doc'),
      'new':('../R4/docnew_dev32.zip','../R4/new32.json','doc')}
def iterate(tag,lo,hi,which=0):
    src,qf,style=sets[tag]
    rows=t.questions(qf)
    with zipfile.ZipFile(src) as f:
        meta=json.loads(f.read('index.json'))
        for j in range(lo,min(hi,len(rows))):
            r=rows[j];v=meta[r['index']]
            assert r['id']==v['id']
            raw=f.read(r['id']+'.jpg');assert hashlib.sha256(raw).hexdigest()==v['sha']
            im=b.Image.open(io.BytesIO(raw)).convert('RGB')
            for u in (r['qs'] if which<0 else r['qs'][which:which+1]):
                yield dict(idx=j,image=im,src=v['sha'],qid=u['id'],q=u['q'],style=style)
def load(name):
    if name in ('25','3'):
        if name=='25':b.MP=MP25
        net,proc=center.getmodel(name)
    elif name=='phi':
        from types import SimpleNamespace
        import internvl2_native as phi
        b.MP=base/'models'/'InternVL2-4B'
        net=phi.load(b.MP,device='cuda:0',attn='sdpa')
        proc=SimpleNamespace(tokenizer=phi.tokenizer())
    elif name=='gemma':
        from transformers import Gemma3ForConditionalGeneration
        b.MP=Path('gemma-3-4b-it').resolve()
        for file,stat in json.loads((b.MP/'source_manifest.txt').read_text()).items():
            assert (b.MP/file).stat().st_size==stat['Size']
        proc=AutoProcessor.from_pretrained(str(b.MP),local_files_only=True)
        net=Gemma3ForConditionalGeneration.from_pretrained(str(b.MP),dtype=DT,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True,use_safetensors=True).eval()
    else:
        loc,cls=assets[name];b.MP=base/'models'/loc
        proc=AutoProcessor.from_pretrained(str(b.MP),local_files_only=True)
        net=cls.from_pretrained(str(b.MP),dtype=DT,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True,use_safetensors=True).eval()
    net.requires_grad_(False)
    net.name_r5=name
    cfg=net.config.text_config
    net.group=3 if name=='pali' else 2 if name=='gemma' else 4
    net.L=len(net.model.language_model.layers)
    net.G=net.L//net.group
    assert net.L%net.group==0
    eos=net.generation_config.eos_token_id
    if not isinstance(eos,list):eos=[eos]
    net.stop_r5=[u for u in eos if u is not None]
    if not net.stop_r5:net.stop_r5=[proc.tokenizer.eos_token_id]
    return net,proc
def identity(net):
    c=net.config.text_config
    return dict(**b.env(),name=net.name_r5,L=net.L,G=net.G,block=net.group,arch=c.model_type,HQ=c.num_attention_heads,
                HK=c.num_key_value_heads,hidden=c.hidden_size,stops=net.stop_r5,adapter=sha(__file__),engine=sha(t.__file__),codec=sha(b.__file__),aux=sha(a.__file__))
def make(net,proc,r):
    name=net.name_r5;im=r['image'];q=r['q']
    tail=('\nAnswer with the shortest answer supported by the document. Output only the answer.' if r['style']=='doc' else '\nAnswer the question using a single word or phrase.')
    if name=='phi':
        import internvl2_native as phi
        packed=phi.inputs(proc.tokenizer,im,q+tail,max_num=6,device='cuda:0')
    elif name=='pali':
        packed=proc(images=im,text='answer en '+q,return_tensors='pt')
    else:
        dialogue=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q+tail)])]
        txt=proc.apply_chat_template(dialogue,tokenize=False,add_generation_prompt=True)
        extra=dict(crop_to_patches=True,max_patches=6) if name=='intern' else {}
        packed=proc(text=[txt],images=[im],return_tensors='pt',**extra)
    vals={k:v.to('cuda',DT) if v.is_floating_point() else v.cuda() for k,v in packed.items() if torch.is_tensor(v)}
    if name not in ('pali','gemma'):vals.pop('token_type_ids',None)
    ids=vals['input_ids']
    marker=getattr(net.config,'image_token_id',None)
    if marker is None:marker=getattr(net.config,'image_token_index',None)
    ix=torch.where(ids[0]==marker)[0];s=int(ix[0]);e=int(ix[-1])+1
    assert len(ix)==e-s and e<ids.shape[1]
    prefix=e+1 if name in ('25','3') else e
    if name=='gemma':assert ids.size(1)+32<1024 and len(ix)==256
    out=net(**vals,use_cache=True,logits_to_keep=1,return_dict=True)
    cache=[tuple(x[:,:,:prefix].contiguous().clone() for x in out.past_key_values[i][:2]) for i in range(net.L)]
    if name in ('25','3'):
        p=net.model.get_rope_index(input_ids=ids,image_grid_thw=vals['image_grid_thw'],attention_mask=vals['attention_mask'])[0]
        start=int(p[0,0,prefix]);assert (p[:,:,prefix:]==torch.arange(start,start+ids.shape[1]-prefix,device='cuda')).all()
    else:start=prefix+int(name=='pali')
    assert all(u[0].size(2)==prefix for u in cache)
    return cache,s,e,start,ids[:,prefix:].clone(),out.logits[0,-1].float(),vals
def position(net,pos,length,batch):
    x=torch.arange(pos,pos+length,device='cuda')
    if net.name_r5 in ('25','3'):return x.view(1,1,-1).expand(3,batch,-1)
    return x.view(1,-1).expand(batch,-1)
def mask(net,bs,L,K,nq):
    m=t.mk_mask(bs,L,K,[])
    if net.name_r5=='pali':
        offset=K-L
        m[:,:,:nq,offset:offset+nq]=0
    return m
class Control:
    def __init__(self,net,cache,nq):self.cache=cache;self.net=net;self.nq=nq
    def __call__(self,mod,q,k,v,attention_mask=None,**kw):
        K,V=self.cache[mod.layer_idx]
        K=torch.cat((K,k),2);V=torch.cat((V,v),2)
        return t.ORIG(mod,q,K,V,mask(self.net,len(q),q.size(2),K.size(2),self.nq),**kw)
def forward(net,pos,ts,control,count=1,steps=1):
    tok=ts.expand(count,-1)
    pp=position(net,pos,tok.size(1),count)
    t.ALL_ATTENTION_FUNCTIONS['sdpa']=control
    try:
        h=net.model.language_model(input_ids=tok,position_ids=pp,use_cache=False,return_dict=True)
        return net.lm_head(h.last_hidden_state[:,-steps:]).float()
    finally:t.ALL_ATTENTION_FUNCTIONS['sdpa']=t.ORIG
def check(net,proc,r):
    cache,s,e,pos,ts,native,vals=make(net,proc,r)
    c=Control(net,cache,ts.size(1));z=forward(net,pos,ts,c)[0,-1]
    ref=net(**vals,use_cache=True,logits_to_keep=1,return_dict=True).logits[0,-1].float()
    assert torch.equal(ref,native)
    d=dict(qid=r['qid'],n=e-s,s=s,start=pos,qs=ts.size(1),shape=list(cache[0][0].shape),
       pos_start=pos,same=int(z.argmax()==native.argmax()),maxerr=float(abs(native-z).max()),
       kl=float((native.softmax(-1)*(native.log_softmax(-1)-z.log_softmax(-1))).sum()))
    print(d,flush=True);return d
@torch.inference_mode()
def main():
    d=Path(sys.argv[1]);d.mkdir(exist_ok=False)
    for name in sys.argv[2:]:
        net,proc=load(name);print('loaded',name,net.L,net.stop_r5)
        a=[check(net,proc,r) for r in iterate('cal',0,2)]
        write(d/f'{name}.json',dict(env=identity(net),pages=a));del net,proc
        import gc
        gc.collect();torch.cuda.empty_cache()
    print('completed',len(sys.argv)-2)
if __name__=='__main__':main()
