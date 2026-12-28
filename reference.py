"""Independent dense reference, parity and BF16 baseline. Never used by candidate runner."""
from pathlib import Path
import thinstore as t, bank, V00b_probe_vision as v
import sys,json,time,torch,zipfile,hashlib,io
from PIL import Image
@torch.inference_mode()
def run():
    name,suite,archive,questions,stop=sys.argv[1:]
    r=Path(name);r.mkdir(exist_ok=False)
    bank.write(r/'env.json',dict(**bank.env(),runner=bank.sha(__file__),engine=bank.sha(t.__file__)))
    t0=time.time();net,proc=bank.model();tk=proc.tokenizer
    v.lm=net.model.language_model;v.net=net;v.proc=proc;v.stop=net.generation_config.eos_token_id
    v.eos=torch.tensor(v.stop,device='cuda').flatten();v.stop=v.eos.tolist()
    with zipfile.ZipFile(archive) as ar:
        rows=t.questions(questions)[:int(stop)]
        for j,row in enumerate(rows):
            im=Image.open(io.BytesIO(ar.read(row['id']+'.jpg'))).convert('RGB')
            torch.cuda.reset_peak_memory_stats();m0=torch.cuda.memory_allocated()
            base,s,e,start=bank.prefix(net,proc,im)
            n=e-s;rr=[]
            for it in row['qs']:
                inp=t.suffix(tk,it['q'],suite);pos=torch.arange(start,start+inp.shape[-1],device='cuda')[None,None].expand(3,1,-1)
                out,_,first=v.encode_batch(inp,pos,base,['bf16'],n+1,s,e+1,24,False,False)
                if j<2:
                    q=it['q']+('\nAnswer with the shortest answer supported by the document. Output only the answer.' if suite=='doc' else '\nAnswer the question using a single word or phrase.')
                    prompt=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=q)])],tokenize=False,add_generation_prompt=True)
                    f=proc(text=[prompt],images=[im],return_tensors='pt')
                    assert torch.equal(inp.cpu(),f['input_ids'][:,e+1:])
                    pp=net.model.get_rope_index(input_ids=f['input_ids'],image_grid_thw=f['image_grid_thw'],attention_mask=f.get('attention_mask'))[0]
                    assert torch.equal(pos.cpu(),pp[:,:,e+1:])
                rr.append(dict(key=it['id'],output=out,reads={'bf16':28*n}))
            bank.write(r/f'i{j:04d}.json',dict(id=row['id'],N=n,B=n,bytes=28*(e+1)*2048,rows=rr,peak=torch.cuda.max_memory_allocated()-m0))
            print(j+1,round(time.time()-t0,1));del base
    print('completed',len(rows))
if __name__=='__main__':run()
