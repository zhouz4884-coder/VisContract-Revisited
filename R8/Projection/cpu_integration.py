"""CPU integration test. Fixed fake tokenizer and image processor, real random Gemma4 and two-turn I/O."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
import json, io, zipfile, tempfile, time
from pathlib import Path
from types import SimpleNamespace as Obj
from PIL import Image
import torch
import projection as pj
import project_core as core
import cpu_test

class Stub:
    def __init__(self,net):
        self.net=net
        self.lm=net.model.language_model
        self.marker=125
        self.tt=self.proc=self
        self.rule={'repo':'tiny','window':512}
        self.ends=[1]
        self.env={}
    def apply_chat_template(self,items,**kw):
        src=items[0]['content'][1]['text']
        seq=[125,41]+[4+ord(v)%80 for v in src[:6]]
        if len(items)>1:
            seq+=[40]+[4+ord(v)%80 for v in items[1]['content']+';'+items[2]['content'][0]['text'][:4]]
        return seq
    def __call__(self,t,**kw):return Obj(input_ids=t)
    def decode(self,t,**kw):return ''.join(chr(65+n%26) for n in t)
    def ask(self,im,q1,answer=None,q2=None):
        suffix=pj.dialog.tokens(self,q1,answer,q2)
        ids=torch.tensor([[2,23,120]+[125]*16+[121,21]+suffix])
        f=dict(input_ids=ids,attention_mask=torch.ones_like(ids))
        f.update(pixel_values=torch.linspace(.05,.95,64*12,dtype=torch.bfloat16).reshape(1,64,12),
                 image_position_ids=torch.tensor([[[i%8,i//8]for i in range(64)]]))
        return f,19
    def prepare(self,r):
        f,end=self.ask(r['image'],r['prompt'])
        return f,torch.arange(3,end),end
    def capture(self,r):
        f,idx,end=self.prepare(r)
        core.forward(self.net,f)
        return Obj(n=len(idx),idx=idx,end=end,check=lambda:None)
    def native(self,f):
        x=self.net.generate(**f,use_cache=True,num_beams=1,do_sample=False,repetition_penalty=1.,max_new_tokens=24)
        return pj.e.Model.answer(self,x[0,f['input_ids'].size(1):].tolist())
def clock():return time.perf_counter()
def run(folder):
    os.chdir(folder)
    netpath=Path('models/tiny')
    cpu_test.model().save_pretrained(netpath)
    Path('predictions.json').write_text('{}')
    im=io.BytesIO()
    Image.new('RGB',(16,16)).save(im,format='PNG')
    b=im.getvalue()
    doc=dict(id='0',sha=pj.sha(b),qs=[dict(id='toy:1',q='one?'),dict(id='toy:2',q='two?')])
    Path('toy.json').write_text(json.dumps([dict(index=0,**doc)]))
    with zipfile.ZipFile('toy.zip','w')as z:
        z.writestr('0.jpg',b);z.writestr('index.json',json.dumps([doc]))
    answer=pj.e.Model.answer
    class Loader(Stub):
        def __init__(self,tag):
            super().__init__(core.tr.Gemma4ForConditionalGeneration.from_pretrained(
                netpath,local_files_only=True,attn_implementation='sdpa',dtype=torch.bfloat16).eval())
        def answer(self,t):return answer(self,t)
    pj.e.Model=Loader
    pj.dialog.native=lambda m,*args:m.ask(*args)
    pj.loaded_reader=lambda:Stub(core.text_only(netpath,'cpu'))
    pj.parse=lambda b,dev:core.parse(b,'cpu')
    pj.tick=clock;pj.before=lambda:(0,clock());pj.peak=lambda _:0
    pj.torch.cuda.get_device_name=lambda:'CPU test'
    pj.torch.cuda.memory_allocated=lambda:0
    args=Obj(mode='build',job='build',source='build',stem='toy',repeats=2,lo=0,hi=1)
    pj.build(args)
    # No raw image or reference JSON is available during the read test.
    Path('toy.zip').rename('withheld')
    Path('build/i0000.json').rename('saved')
    Path('build/env.json').rename('metadata')
    args.mode='read';args.job='read'
    pj.read(args)
    Path('saved').rename('build/i0000.json')
    Path('metadata').rename('build/env.json')
    pj.compare(args)
    out=json.loads(Path('read/i0000.json').read_bytes())
    assert len(out['trials'])==2 and len(out['trials'][0])==2
    print('synthetic build, self-history, 2 repeats and compare passed. CPU test timings not used.')
if __name__=='__main__':
    cwd=Path.cwd()
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)as d:
        try:
            with torch.inference_mode():run(d)
        finally:os.chdir(cwd)

