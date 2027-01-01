import os,sys,hashlib,json,time,random,inspect,traceback
from pathlib import Path
import numpy as np,torch,transformers as tr
from types import SimpleNamespace as NS
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(tag):
    t=time.time()
    assert torch.cuda.device_count()==1 and '3090' in torch.cuda.get_device_name()
    assert __debug__ and tag in ['Q','E']
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    random.seed(16061437);torch.manual_seed(16061437);np.random.seed(16061437)
    root=os.environ['M_'+tag]; dt=torch.bfloat16
    proc=tr.AutoProcessor.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    cls=tr.Qwen2_5_VLForConditionalGeneration if tag=='Q' else tr.Gemma4ForConditionalGeneration
    print('loading',tag,tr.__version__,torch.__version__,flush=True)
    net=cls.from_pretrained(root,local_files_only=True,dtype=dt,device_map={'':'cuda:0'},attn_implementation='eager',use_safetensors=True).eval().requires_grad_(False)
    lm=net.model.language_model;cfg=lm.config
    mod=sys.modules[type(lm).__module__]
    assert len(lm.layers)=={'Q':28,'E':42}[tag] and cfg._attn_implementation=='eager'
    eos=net.generation_config.eos_token_id
    if type(eos)==int:eos=[eos]
    spec=[];owners=[];last={}
    for j,layer in enumerate(lm.layers):
        h=layer.self_attn
        typ=cfg.layer_types[j]
        if not getattr(h,'is_kv_shared_layer',False):last[typ]=j
        owners.append(last[typ])
        spec.append(dict(i=j,owner=owners[j],type=typ,scale=float(h.scaling),window=h.sliding_window,dim=h.head_dim,groups=h.num_key_value_groups,qnorm=hasattr(h,'q_norm'),knorm=hasattr(h,'k_norm')))
    assert owners==(list(range(28)) if tag=='Q' else list(range(24))+([22]*5+[23])*3)
    info=dict(tag=tag,model=cls.__name__,tr=tr.__version__,torch=torch.__version__,source=sha(inspect.getfile(type(lm))),load=time.time()-t,alloc=torch.cuda.memory_allocated(),gpu=torch.cuda.get_device_name(),eos=eos,rope=str(cfg.rope_scaling if tag=='Q' else cfg.rope_parameters),cap=getattr(cfg,'final_logit_softcapping',None),slots=spec)
    print('loaded',tag,info['load'],info['alloc'],info['eos'],flush=True)
    return NS(tag=tag,net=net,lm=lm,proc=proc,cfg=cfg,mod=mod,orig=mod.eager_attention_forward,owners=owners,info=info,eos=eos)
if __name__=='__main__':
    tag=sys.argv[1]
    queue=Path('runtime')/('queue_'+tag+'_'+sys.argv[2]);queue.mkdir(exist_ok=False)
    m=load(tag)
    (queue/'env.json').write_text(json.dumps(m.info,indent=2))
    for index in range(150):
        job=queue/(str(index)+'.json')
        deadline=time.time()+21600
        while not job.exists():
            if time.time()>deadline:sys.exit(0)
            time.sleep(1)
        j=json.loads(job.read_text())
        if j['name']=='end':break
        assert j['name'] in ('calcheck','pilot','experiment','recheck','render_tests')
        print('start',index,j,time.strftime('%F %T'),flush=True)
        status='ok';stamp=time.time()
        try:
            for k in list(sys.modules):
                if k in ('adapter16','edits16','run16','render16','pred16','freeze16','diag16','panels16','support16'):sys.modules.pop(k)
            path=Path('src')/(j['name']+'.py')
            assert sha(path)==j['sha']
            with torch.no_grad():exec(compile(path.read_bytes(),str(path),'exec'),{'__name__':'__main__','model':m,'job':j})
        except Exception:
            traceback.print_exc();status='error'
        finally:
            m.mod.eager_attention_forward=m.orig
            import gc
            gc.collect();torch.cuda.empty_cache()
        rec=dict(status=status,sec=time.time()-stamp,peak=torch.cuda.max_memory_allocated())
        (queue/(str(index)+'.done')).write_text(json.dumps(rec))
        print('END',index,rec,flush=True)
