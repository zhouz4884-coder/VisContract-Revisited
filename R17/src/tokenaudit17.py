from read17 import *
from render16 import _template,_boundary
import os,sys,transformers as tr
from llama16 import tokenizer
from support17 import inputs
t=sys.argv[1]
if t=='L':
    os.environ['M_L']=str(Path.cwd().parents[3]/'models/Llama-3.1-8B-Instruct')
    proc=tokenizer()
else:proc=tr.AutoProcessor.from_pretrained(os.environ['M_'+t],local_files_only=True,trust_remote_code=False)
pieces=[];fulls=[]
for x in inputs('natural'):
    r=read_order(x,0)
    intro,p,v,spans,qs=material(x,r)
    text=_template(proc,t,intro+p+v+qs[0])
    tok=proc.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    off=tok['offset_mapping'];start=text.index(v)
    sz=_boundary(off,start+len(v))-_boundary(off,start)
    nv=sum(any(hi>start+i and lo<start+j for i,j in spans) for lo,hi in off)
    pieces.append(sz-2*nv)
    fulls.append(max(len(proc.tokenizer.encode(val,add_special_tokens=False))for val in x['values']))
assert min(pieces)>=0
print(t,len(pieces),min(pieces),max(fulls),flush=True)
