"""Synthetic CPU control using the same Transformers release, not checkpoint inference."""
import os
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
os.environ['HF_HUB_OFFLINE']='1'
import tempfile,sys,json,hashlib,subprocess,time
from pathlib import Path
import torch,transformers as tr
from project_core import *

torch.set_num_threads(1)
def model():
    torch.manual_seed(54321)
    text=tr.Gemma4TextConfig(vocab_size=128,vocab_size_per_layer_input=128,hidden_size=64,
        hidden_size_per_layer_input=8,intermediate_size=112,head_dim=16,global_head_dim=32,
        num_attention_heads=4,num_key_value_heads=1,num_hidden_layers=10,num_kv_shared_layers=5,
        layer_types=(['sliding_attention']*4+['full_attention'])*2,
        sliding_window=512,max_position_embeddings=512,final_logit_softcapping=30.)
    vision=tr.Gemma4VisionConfig(hidden_size=32,head_dim=16,num_attention_heads=2,num_key_value_heads=2,
        intermediate_size=64,num_hidden_layers=1,patch_size=2,pooling_kernel_size=2,position_embedding_size=64)
    c=tr.Gemma4Config(text_config=text,vision_config=vision,image_token_id=125,audio_token_id=124,video_token_id=123,
        boi_token_id=120,eoi_token_id=121,boa_token_id=119,eoa_token_id=118,eos_token_id=1,pad_token_id=0)
    c._attn_implementation='sdpa'
    return tr.Gemma4ForConditionalGeneration(c).eval().requires_grad_(False).to(torch.bfloat16)
def result(net,pack):
    ids,eos,s,_=greedy(net,pack,[1],time.perf_counter)
    return dict(ids=ids,eos=eos,first=hashlib.sha256(s.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
def check(d):
    starter=model();verify_model(starter)
    starter.save_pretrained(d)
    net=tr.Gemma4ForConditionalGeneration.from_pretrained(d,dtype=torch.bfloat16,
        attn_implementation='sdpa',local_files_only=True,use_safetensors=True).eval().requires_grad_(False)
    n=16;before=[2,23,120];bridge=[121,21]
    pixels=torch.rand(1,64,12,dtype=torch.bfloat16)
    pos=torch.tensor([[[i%8,i//8]for i in range(64)]])
    img=dict(pixel_values=pixels,image_position_ids=pos)
    p=Projection(before,bridge,125,project(net,img))
    assert len(p.rows)==n
    blob=p.blob();assert len(blob)==32+4*5+2*16*64
    try:parse(blob[:-2],'cpu')
    except AssertionError:pass
    else:raise ValueError('short file accepted')
    (d/'page.bin').write_bytes(blob)
    rows=[];suffix=[31,13,7,18,9]
    for turn in range(2):
        ids=torch.tensor([p.ids(suffix)])
        f=dict(**img,input_ids=ids,attention_mask=torch.ones_like(ids))
        native=result(net,f)
        projected=result(net,joint_input(net,parse(blob,'cpu'),suffix))
        assert native==projected
        rows.append(dict(prompt=suffix,native=native))
        suffix=suffix+native['ids']+[10]*33
    return rows
def read_only(d):
    item=parse((d/'page.bin').read_bytes(),'cpu')
    net=text_only(d,'cpu')
    rows=json.loads((d/'cases.json').read_bytes())
    for row in rows:
        actual=result(net,joint_input(net,item,row['prompt']))
        assert actual==row['native'],(actual,row['native'])
    print('text-only child: matching first logits and complete output IDs on both inputs')
if __name__=='__main__':
    with torch.inference_mode():
        if len(sys.argv)>1:read_only(Path(sys.argv[1]))
        else:
            with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)as d:
                d=Path(d)
                rows=check(d);(d/'cases.json').write_text(json.dumps(rows),encoding='utf8')
                subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(d)],check=True)
                print('verified: two prompts, raw vs projected vs separate text-only model; suffix lengths',
                      [len(r['prompt'])for r in rows], 'generated lengths',[len(r['native']['ids'])for r in rows])

