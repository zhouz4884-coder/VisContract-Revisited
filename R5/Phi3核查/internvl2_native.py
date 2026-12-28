"""Load the pinned OpenGVLab/InternVL2-4B as a native Transformers model.
No remote code, pickle, from_pretrained model, or modifications to the source folder.
Use official 4.57.6, PyTorch, safetensors and sentencepiece. Supply a local weight folder.
"""
import hashlib, json, re
from pathlib import Path

import torch
import transformers
from transformers import (InternVLConfig, InternVLForConditionalGeneration, InternVLVisionConfig,
                          Phi3Config, LlamaTokenizer)
from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
OFFICIAL=HERE/"official"
REV="6eb21ec278fbdb03b751a3d48d8dfc9724e05608"
CTX=32013
END=32007
PIN={
"config.json":"0f5b07a3114ae1500eee82b05f7cc059e225e18e2a6c23c69b3b75bcb574d5eb",
"model.safetensors.index.json":"8d6b962de4a7d496ae79de35b471af79f40cb7e7b41cb5a0c157548f771f2d8c",
"pins.json":"4f120e921b50ddf1e002fc582fccf902b6fe5049988ce7d4c6fc8868fbd652c3",
"tokenizer.model":"9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
"tokenizer_config.json":"4c772d1ba4150b17d7a2a66f8b6bb6ff0df484ddeb547a60e5c6aed23f7989d9",
"added_tokens.json":"e71a94a0bd27f373bf0be1eefa963aeba6a8fd59fe5495b8cea5214f83f7c439",
"special_tokens_map.json":"f877c545fc2db4e95a6afb134d6f3072ae9207af1c8160f7ebbb627e5f5da4ad",
"model-00001-of-00002.safetensors.header.json":"130b9414022bada8fb648463de96c1e47c667abeb51c0bbe8c22e1fcec284db3",
"model-00002-of-00002.safetensors.header.json":"0b945cb193a8d1315c1e153a87e831bb19ea4e72dffeab9e97f2243b972a885d"}
def check(ok,reason):
    if not ok:raise ValueError(reason)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(file):
    p=OFFICIAL/file
    check(sha(p)==PIN[file],"unrecognized public metadata "+file)
    return json.loads(p.read_bytes())
def config(attn='sdpa'):
    check(transformers.__version__=='4.57.6',"this mapping is pinned to transformers 4.57.6")
    check(attn in ('sdpa','eager'),"unsupported attention backend")
    d=read("config.json");v=d["vision_config"];t=d['llm_config']
    # Construct a whitelist. In particular never transfer auto_map or backend preferences.
    common="hidden_size intermediate_size num_hidden_layers num_attention_heads hidden_act attention_dropout".split()
    tx=Phi3Config(**{k:t[k] for k in common+"vocab_size num_key_value_heads rms_norm_eps max_position_embeddings original_max_position_embeddings pad_token_id bos_token_id eos_token_id tie_word_embeddings rope_theta rope_scaling sliding_window".split()},attn_implementation=attn)
    vis=InternVLVisionConfig(**{k:v[k] for k in common+"layer_norm_eps image_size patch_size norm_type".split()},
                attention_bias=v["qkv_bias"],use_qk_norm=v["qk_normalization"],use_mean_pooling=True,
                layer_scale_init_value=v["initializer_factor"],attn_implementation=attn)
    check(tx.rope_scaling['type']=='longrope' and not tx.tie_word_embeddings,'unexpected text configuration')
    return InternVLConfig(vision_config=vis,text_config=tx,image_token_id=CTX,image_seq_length=256,
                downsample_ratio=.5,vision_feature_layer=-1,vision_feature_select_strategy='default',
                projector_hidden_act='gelu',tie_word_embeddings=False,attn_implementation=attn,
                pad_token_id=32000,bos_token_id=1,eos_token_id=END)

def names(source):
    if source.startswith('language_model.model.'):
        return ['model.language_model.'+source[len('language_model.model.'):]]
    if source=='language_model.lm_head.weight':return ['lm_head.weight']
    if source.startswith('mlp1.'):
        _,i,which=source.split('.')
        return ['model.multi_modal_projector.'+{'0':'layer_norm','1':'linear_1','3':'linear_2'}[i]+'.'+which]
    check(source.startswith('vision_model.'),'unknown tensor '+source)
    n='model.vision_tower.'+source[len('vision_model.'):]
    for a,b in [('embeddings.class_embedding','embeddings.cls_token'),
                ('embeddings.position_embedding','embeddings.position_embeddings'),
                ('embeddings.patch_embedding.','embeddings.patch_embeddings.projection.'),
                ('encoder.layers.','encoder.layer.'),('.norm1.','.layernorm_before.'),
                ('.norm2.','.layernorm_after.'),('.ls1','.lambda_1'),('.ls2','.lambda_2'),
                ('.attn.proj.','.attention.projection_layer.')]:
        n=n.replace(a,b)
    if '.attn.qkv.' in n:
        return [n.replace('.attn.qkv.',f'.attention.{part}_proj.') for part in 'qkv']
    return [n]

def map_state(old,expected):
    result={}
    for k,v in old.items():
        dst=names(k)
        check(v.dtype==torch.bfloat16,"expected BF16 "+k)
        if len(dst)==3:check(v.shape[0]%3==0,"invalid fused QKV")
        chunks=v.chunk(len(dst),dim=0) if len(dst)==3 else (v,)
        for nk,chunk in zip(dst,chunks,strict=True):
            check(nk not in result and nk in expected and chunk.shape==expected[nk].shape,"invalid mapping "+nk)
            result[nk]=chunk
    check(set(result)==set(expected),"missing keys: "+str(sorted(set(expected)-set(result))[:3]))
    return result

def materialize(model,old):
    # Runtime tags and model bytes stay separate. Non-persistent RoPE buffers require real storage.
    out=model.load_state_dict(map_state(old,model.state_dict()),strict=True,assign=True)
    check(not out.missing_keys and not out.unexpected_keys,"state dict disagreement")
    model.model.language_model.rotary_emb=Phi3RotaryEmbedding(model.config.text_config,device="cpu")
    check(not any(x.is_meta for x in list(model.parameters())+list(model.buffers())),"meta member after mapping")
    return model.eval().requires_grad_(False)

def load(weights,device='cpu',attn='sdpa'):
    p=Path(weights).resolve(strict=True)
    files=read("pins.json")
    check(files['revision']==REV and len(files['weights'])==2,"revision mismatch")
    index=read("model.safetensors.index.json")["weight_map"]
    # No local config or executable module is read from the supplied checkpoint.
    old={}
    for name,f in files['weights'].items():
        path=p/name
        check(path.stat().st_size==f["size"] and sha(path)==f["sha256"],"wrong local shard "+name)
        tensors=load_file(str(path),device="cpu")
        check(set(tensors)=={k for k,v in index.items() if v==name},"wrong shard contents")
        old.update(tensors)
    cfg=config(attn)
    with torch.device("meta"):model=InternVLForConditionalGeneration(cfg)
    model=materialize(model,old).to(device=device)
    model.generation_config.eos_token_id=END
    model.generation_config.pad_token_id=32000
    return model

def tokenizer():
    for f in ['tokenizer_config.json','special_tokens_map.json','added_tokens.json','tokenizer.model']:
        check(sha(OFFICIAL/f)==PIN[f],"tokenizer metadata mismatch")
    tok=LlamaTokenizer.from_pretrained(str(OFFICIAL),local_files_only=True)
    check(len(tok)==32020 and tok.bos_token_id==1 and tok.convert_tokens_to_ids('<|end|>')==END,"tokenization mismatch")
    check(all(tok.convert_tokens_to_ids(k)==v for k,v in read("added_tokens.json").items()),"wrong added tokens")
    return tok

# Literal phi3-chat formatting in the pinned official conversation template. Single image, no history.
SYSTEM='你是由上海人工智能实验室联合商汤科技开发的书生多模态大模型，英文名叫InternVL, 是一个有用无害的人工智能助手。'
def render(question,n_tiles):
    check(n_tiles>=1 and not re.search(r'<(?:image>|img>|/img>|IMG_CONTEXT>|\|)',question),"expected one image and a plain question")
    return ('<|system|>\n'+SYSTEM+'<|end|><|user|>\n<img>'+'<IMG_CONTEXT>'*(n_tiles*256)
            +'</img>\n'+question+'<|end|><|assistant|>\n')

def tile(image,max_num=12):
    # OpenGVLab dynamic patches, including thumbnail. max_num bounds tiles before thumbnail.
    check(isinstance(max_num,int) and 1<=max_num<=12,"max_num outside official 1..12 bounds")
    image=image.convert("RGB")
    w,h=image.size
    candidates={(i,j) for n in range(1,max_num+1) for i in range(1,n+1) for j in range(1,n+1) if i*j<=max_num}
    best=float("inf");grid=None
    for i,j in sorted(candidates,key=lambda v:v[0]*v[1]):
        err=abs(w/h-i/j)
        if err<best or (err==best and w*h>448*448*i*j/2):
            grid=(i,j);best=err
    cols,rows=grid
    canvas=image.resize((448*cols,448*rows))
    result=[canvas.crop((x*448,y*448,(x+1)*448,(y+1)*448)) for y in range(rows) for x in range(cols)]
    if len(result)>1:result.append(image.resize((448,448)))
    return result
def inputs(tok,image,question,max_num=12,device="cpu",dtype=torch.bfloat16):
    import numpy as np
    tiles=tile(image,max_num)
    raw=np.stack([np.asarray(im,dtype=np.uint8) for im in tiles],axis=0)
    px=torch.from_numpy(raw).permute(0,3,1,2).float().div_(255.)
    px.sub_(px.new_tensor([.485,.456,.406]).view(1,3,1,1)).div_(px.new_tensor([.229,.224,.225]).view(1,3,1,1))
    encoded=tok(render(question,len(tiles)),return_tensors='pt')
    ids=encoded['input_ids']
    check(int((ids==CTX).sum())==len(tiles)*256 and ids[0,0].item()==1,"invalid image span or BOS")
    return dict(input_ids=ids.to(device),attention_mask=encoded["attention_mask"].to(device),
                pixel_values=px.to(device=device,dtype=dtype))
