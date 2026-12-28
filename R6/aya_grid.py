"""Sensitivity check, not a replacement for the primary single-tile protocol. Preserve all template markers."""
from pathlib import Path
import torch,time,sys,json
import engine,run
class Multi(engine.Model):
    def prepare(self,r):
        q=r['prompt']+('\nAnswer with the shortest answer supported by the document. Output only the answer.'if r['style']=='doc'else'\nAnswer the question using a single word or phrase.')
        chat=[dict(role='user',content=[dict(type='image'),dict(type='text',text=q)])]
        prompt=self.proc.apply_chat_template(chat,tokenize=False,add_generation_prompt=True)
        f=self.proc(text=[prompt],images=[r['image']],return_tensors='pt',crop_to_patches=True,max_patches=4)
        args={k:v.to('cuda',engine.DT)if v.is_floating_point()else v.cuda()for k,v in f.items()if torch.is_tensor(v)}
        args.pop('token_type_ids',None)
        ids=args['input_ids'];idx=(ids[0]==self.marker).nonzero().flatten()
        assert 169<=idx.numel()<=845 and idx.numel()%169==0 and ids.size(1)+24<4096
        assert idx.numel()==args['pixel_values'].size(0)*169
        end=int(idx[-1])+1;assert end<ids.size(1)
        return args,idx,end
@torch.inference_mode()
def main():
    name,key=sys.argv[1:3];folder=Path(name);folder.mkdir(exist_ok=False)
    m=Multi(key);assert key=='A';st=time.time()
    engine.write(folder/'env.json',dict(**m.env,script=engine.digest(__file__),driver=engine.digest(run.__file__),argv=sys.argv))
    j=0
    for task in ['doc','chart']:
        for r in engine.iterate(task,0,24):
            rec=run.one(m,r,False)
            engine.write(folder/f'i{j:04d}.json',rec)
            j+=1;print(j,task,rec['input']['n'],rec['control']['top_same'],round(time.time()-st,1),torch.cuda.max_memory_allocated()//2**20)
    print('completed',j)
if __name__=='__main__':main()