"""Gemma 4 BF16 visual projection. One self-contained image blob, no question or answer."""
from dataclasses import dataclass
import hashlib, inspect, struct, sys
from pathlib import Path
import torch
import transformers as tr
from transformers.modeling_outputs import BaseModelOutputWithPooling

CODE_SHA='a6d2bf3da6693806d91c29c8da34378565d6f1159cc2a483308228ded411ea55'
HEAD=struct.Struct('<4s7I')
@dataclass
class Projection:
    before:list
    bridge:list
    marker:int
    rows:torch.Tensor
    def ids(self,suffix):
        return self.before+[self.marker]*self.rows.shape[0]+self.bridge+list(suffix)
    def blob(self):
        x=self.rows
        assert sys.byteorder=='little' and x.dtype==torch.bfloat16 and x.ndim==2
        N,D=x.shape;b=self.before+self.bridge
        assert N>0 and D>0 and self.marker not in b
        head=HEAD.pack(b'R8PJ',1,N,D,len(self.before),len(self.bridge),self.marker,16)
        raw=x.detach().to('cpu').contiguous().view(torch.uint8).numpy().tobytes()
        out=head+struct.pack('<'+str(len(b))+'I',*b)+raw
        assert len(out)==HEAD.size+4*len(b)+2*N*D
        return out
def parse(blob,device):
    assert sys.byteorder=='little' and len(blob)>=HEAD.size
    magic,version,N,D,npre,nsep,marker,bits=HEAD.unpack_from(blob)
    assert (magic,version,bits)==(b'R8PJ',1,16) and N and D
    off=HEAD.size+4*(npre+nsep)
    assert len(blob)==off+2*N*D
    ids=list(struct.unpack_from('<'+str(npre+nsep)+'I',blob,HEAD.size))
    assert marker not in ids
    v=torch.frombuffer(bytearray(memoryview(blob)[off:]),dtype=torch.bfloat16).view(N,D).to(device)
    return Projection(ids[:npre],ids[npre:],marker,v)
def project(net,values):
    # Native Gemma4Model.get_image_features already applies the vision-language projection.
    out=net.get_image_features(values['pixel_values'],values['image_position_ids'],return_dict=True)
    assert len(out.pooler_output)==1
    return out.pooler_output[0].to(dtype=torch.bfloat16).contiguous()
def verify_model(net):
    fp=Path(inspect.getfile(type(net)))
    assert tr.__version__=='5.22.1' and type(net).__name__=='Gemma4ForConditionalGeneration'
    assert hashlib.sha256(fp.read_bytes()).hexdigest()==CODE_SHA
    t=net.config.text_config
    assert t.use_bidirectional_attention is None and t.hidden_size_per_layer_input
def text_only(path,device='cuda:0',backend='sdpa'):
    # Do not construct either encoder or their projectors in the reader.
    cfg=tr.Gemma4Config.from_pretrained(path,local_files_only=True)
    cfg.vision_config=None;cfg.audio_config=None
    dev={'':device} if str(device).startswith('cuda') else None
    net,details=tr.Gemma4ForConditionalGeneration.from_pretrained(
        path,config=cfg,dtype=torch.bfloat16,device_map=dev,attn_implementation=backend,
        local_files_only=True,trust_remote_code=False,use_safetensors=True,output_loading_info=True)
    missing=details.get('missing_keys',[])
    assert not set(missing)-{'lm_head.weight'},missing
    assert not details.get('mismatched_keys') and not details.get('error_msgs')
    if missing:assert net.lm_head.weight.data_ptr()==net.get_input_embeddings().weight.data_ptr()
    assert all(getattr(net.model,n,None) is None for n in ('vision_tower','audio_tower','embed_vision','embed_audio'))
    assert all(k.startswith(('model.language_model.','lm_head.'))for k,_ in net.named_parameters())
    net.eval().requires_grad_(False)
    verify_model(net)
    return net
def joint_input(net,item,suffix):
    t=net.config.text_config
    assert item.marker==net.config.image_token_id and item.rows.shape[1]==t.hidden_size
    ids=item.ids(suffix)
    assert ids.count(item.marker)==len(item.rows) and len(ids)+24<t.sliding_window
    ids=torch.tensor([ids],dtype=torch.long,device=item.rows.device)
    # The native wrapper replaces placeholder IDs with pad for token-identity PLEs.
    # Supplying only inputs_embeds would lose that distinction.
    mm=BaseModelOutputWithPooling(pooler_output=(item.rows,))
    return dict(input_ids=ids,attention_mask=torch.ones_like(ids),mm_encoder_outputs={'image':mm})
def forward(net,inputs):
    return net(**inputs,return_dict=True,logits_to_keep=1,use_cache=True)
def greedy(net,inputs,ends,stamp,limit=24):
    y=forward(net,inputs);new=[];seq_len=inputs['input_ids'].size(1)
    for j in range(limit):
        logits=y.logits[0,-1]
        if j==0:first=logits
        token=logits.argmax().view(1,1)
        n=token.item()
        if j==0:tt=stamp()
        if n in ends:break
        new.append(n)
        if j+1<limit:
            y=forward(net,dict(input_ids=token,past_key_values=y.past_key_values))
    return new,len(new)<limit,first,tt

