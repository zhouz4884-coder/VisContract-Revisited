"""Offline CPU validation only: real weight headers and a reduced random model."""
from pathlib import Path
import math,torch,json,transformers
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TV
import internvl2_native as x

torch.set_num_threads(3)
def check_map():
    c=x.config()
    with torch.device("meta"):
        model=x.InternVLForConditionalGeneration(c)
    params=model.state_dict()
    src={}
    index=x.read('model.safetensors.index.json')
    for fn,stat in x.read("pins.json")['weights'].items():
        rows=x.read(fn+".header.json")
        rows.pop("__metadata__",None)
        order=sorted(rows,key=lambda k:rows[k]['data_offsets'][0])
        off=0
        for k in order:
            a=rows[k]
            assert k not in src and index['weight_map'][k]==fn
            assert a['dtype']=='BF16'
            assert a['data_offsets']==[off,off+math.prod(a['shape'])*2]
            off=a["data_offsets"][1]
            src[k]=torch.empty(a['shape'],device="meta",dtype=torch.bfloat16)
        assert off+[54576,11592][int(fn[6:11])-1]==stat['size']
    assert set(src)==set(index['weight_map'])
    mapped=x.map_state(src,params)
    model.load_state_dict(mapped,assign=True,strict=True)
    assert sum(v.numel()*2 for v in mapped.values())==index['metadata']['total_size']
    assert len(src)==541 and len(mapped)==637
    assert set(k for k,b in model.named_buffers() if b.is_meta)=={'model.language_model.rotary_emb.inv_freq'}
    assert model.model.language_model.layers[0].self_attn.head_dim==96
    assert c.text_config.num_key_value_heads==32 and c.vision_config.attention_bias is True
    return {'old':len(src),'native':len(mapped),'elements':sum(v.numel() for v in mapped.values()),
            'payload':index['metadata']['total_size'],'meta_buffers':[k for k,b in model.named_buffers() if b.is_meta]}
def touch_rope(rope):
    metrics={}
    cfg=rope.config
    for n in [4096,4097,127]:
        pos=torch.tensor([[0,1,n-1]])
        vals=rope(torch.zeros(1,3,96),pos)
        theta=cfg.rope_theta
        factor=cfg.rope_scaling['long_factor' if n>4096 else 'short_factor']
        inv=1/(torch.tensor(factor)*(theta**(torch.arange(0,96,2)/96)))
        omega=pos.float()[...,None]*inv
        omega=torch.cat([omega,omega],-1)
        mag=math.sqrt(1+math.log(131072/4096)/math.log(4096))
        ref=[omega.cos()*mag,omega.sin()*mag]
        diff=max(float(abs(v-w).max()) for v,w in zip(vals,ref))
        metrics[str(n)]=diff
        assert diff<1e-5,(n,diff)
    return metrics
def tiny_config():
    cfg=x.config()
    tx=cfg.text_config
    tx.num_attention_heads=tx.num_key_value_heads=1
    tx.hidden_size=96;tx.intermediate_size=192;tx.num_hidden_layers=2
    v=cfg.vision_config
    v.num_hidden_layers=2;v.hidden_size=32;v.intermediate_size=64;v.num_attention_heads=4
    return cfg

def check_vision_equations(model, old, pixels):
    """An independent FP32 calculation from the original fused tensor layout, not remote code."""
    s={name:weight.float() for name,weight in old.items() if name.startswith(('vision_model.','mlp1.'))}
    def affine(a,p):return F.linear(a,s[p+".weight"],s[p+".bias"])
    def norm(a,p,eps):return F.layer_norm(a,(a.shape[-1],),s[p+".weight"],s[p+".bias"],eps)
    d="vision_model.embeddings."
    a=F.conv2d(pixels.float(),s[d+'patch_embedding.weight'],s[d+'patch_embedding.bias'],stride=14)
    a=torch.cat((s[d+'class_embedding'].expand(len(a),-1,-1),a.flatten(2).transpose(1,2)),dim=1)+s[d+'position_embedding']
    for i in range(2):
        p=f"vision_model.encoder.layers.{i}."
        q,k,v=affine(norm(a,p+'norm1',1e-6),p+'attn.qkv').view(len(a),1025,3,4,8).permute(2,0,3,1,4).unbind(0)
        attention=((q*8**(-.5))@k.transpose(-2,-1)).softmax(-1)
        y=(attention@v).transpose(1,2).reshape(len(a),1025,32)
        a=a+s[p+'ls1']*affine(y,p+'attn.proj')
        a=a+s[p+'ls2']*affine(F.gelu(affine(norm(a,p+'norm2',1e-6),p+'mlp.fc1')),p+'mlp.fc2')
    x0=a[:,1:].reshape(len(a),16,2,16,2,32).permute(0,1,3,2,4,5).reshape(len(a),256,128)
    independent=affine(F.gelu(affine(norm(x0,"mlp1.0",1e-5),"mlp1.1")),"mlp1.3")
    native=model.float().model.get_image_features(pixel_values=pixels.float())
    torch.testing.assert_close(native,independent,rtol=1e-4,atol=1e-5)
    return float((native-independent).abs().max())
@torch.no_grad()
def tiny():
    torch.manual_seed(9149)
    tok=x.tokenizer()
    cfg=tiny_config()
    full=x.InternVLForConditionalGeneration(cfg).eval().to(dtype=torch.bfloat16)
    # Use the exact same serialization layout as the public header, with tiny dimensions.
    state=full.state_dict();old={}
    for src in x.read('model.safetensors.index.json')['weight_map']:
        names=x.names(src)
        if not all(k in state for k in names):continue
        old[src]=torch.cat([state[k].clone() for k in names]) if len(names)>1 else state[names[0]].clone()
    with torch.device('meta'):
        model=x.InternVLForConditionalGeneration(tiny_config())
    model=x.materialize(model,old)
    assert all(torch.equal(state[k],model.state_dict()[k]) for k in state)
    assert model.lm_head.weight.data_ptr()!=model.get_input_embeddings().weight.data_ptr()
    rope=touch_rope(model.model.language_model.rotary_emb)
    # Keep image size, 14px patches, 256 positions and head size 96. No external image.
    im=Image.frombytes("RGB",(900,450),torch.randint(0,256,(450,900,3),dtype=torch.uint8).numpy().tobytes())
    batch=x.inputs(tok,im,"What is visible?",max_num=2)
    assert batch["pixel_values"].shape==(3,3,448,448)
    canvas=im.resize((896,448))
    imgs=[canvas.crop((i,0,i+448,448)) for i in [0,448]]+[im.resize((448,448))]
    manual=torch.stack([TV.normalize(TV.to_tensor(i),[.485,.456,.406],[.229,.224,.225])for i in imgs]).bfloat16()
    assert torch.equal(manual,batch['pixel_values'])
    ids=batch['input_ids'];positions=torch.where(ids[0]==x.CTX)[0]
    assert len(positions)==768 and positions[-1]-positions[0]+1==len(positions)
    assert int(ids[0,positions[0]-1])==32011 and int(ids[0,positions[-1]+1])==32012
    # Explicitly test fused QKV and V2 tile coordinate layout.
    w=old["vision_model.encoder.layers.0.attn.qkv.weight"].float()
    b=old["vision_model.encoder.layers.0.attn.qkv.bias"].float()
    data=torch.randn(7,w.shape[1])
    for v,k in zip(F.linear(data,w,b).chunk(3,-1),['q','k','v']):
        a=getattr(model.model.vision_tower.encoder.layer[0].attention,k+'_proj')
        torch.testing.assert_close(v,F.linear(data,a.weight.float(),a.bias.float()))
    vision=model.model.vision_tower(batch["pixel_values"]).last_hidden_state[:,1:]
    manual=vision.reshape(3,16,2,16,2,32).permute(0,1,3,2,4,5).reshape(3,256,128)
    projection=model.model.multi_modal_projector(manual)
    features=model.model.get_image_features(pixel_values=batch['pixel_values'])
    assert torch.equal(projection,features)
    embeds=model.get_input_embeddings()(ids).clone()
    embeds[ids==x.CTX]=features.reshape(-1,96)
    direct=model(**batch,use_cache=False,logits_to_keep=1).logits
    by_hand=model.lm_head(model.model.language_model(inputs_embeds=embeds,attention_mask=batch['attention_mask'],use_cache=False).last_hidden_state[:,-1:])
    assert torch.equal(direct,by_hand)
    out=model.generate(**batch,do_sample=False,max_new_tokens=3,eos_token_id=x.END,pad_token_id=32000)
    e=int(positions[-1])+1
    pre=model(input_ids=ids[:,:e],pixel_values=batch['pixel_values'],attention_mask=batch['attention_mask'][:,:e],use_cache=True,logits_to_keep=1)
    rep=model(input_ids=ids[:,e:],past_key_values=pre.past_key_values,attention_mask=batch['attention_mask'],use_cache=True,logits_to_keep=1)
    diff=float((rep.logits-direct).abs().max())
    assert torch.isfinite(rep.logits).all() and torch.equal(rep.logits.argmax(-1),direct.argmax(-1))
    eq_error=check_vision_equations(model,old,batch["pixel_values"][:1])
    return dict(tiny_layers=[2,2],q_heads=1,head_dim=96,hidden=96,vision_hidden=32,
                vision_fp32_equations_absmax=eq_error,
                manual_image_match=True,layout_match=True,manual_logits_equal=True,split_argmax=True,
                split_absmax=diff,rope_error=rope,generated_n=out.shape[1]-ids.shape[1],tokenizer_n=len(tok),
                multimodal_tokens=ids.shape[1],visual_positions=len(positions))
if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions must remain enabled")
    a=check_map()
    print('Shape check:',a,flush=True)
    b=tiny()
    print(json.dumps(dict(transformers=transformers.__version__,torch=torch.__version__,header=a,synthetic=b),indent=2))
