"""Third backbone rendering audit on CAL only."""
import os,sys,json,time,torch
from types import SimpleNamespace as NS
from pathlib import Path
import transformers as tr
def tokenizer():
    tok=tr.AutoTokenizer.from_pretrained(os.environ['M_L'],local_files_only=True,trust_remote_code=False)
    def template(*args,**kw):
        return tok.apply_chat_template(*args,date_string='01 Jan 2027',**kw)
    class Processor(NS):
        def __call__(self,text,**kw):return tok(text,**kw)
    return Processor(tokenizer=tok,apply_chat_template=template,chat_template=tok.chat_template)
if __name__=='__main__':
    from render16 import freeze_cal,VARIANTS,VISUAL
    import traceback
    p=tokenizer()
    x=list(map(json.loads,Path('input/cal_inputs.jsonl').read_text().splitlines()))
    r={};err=[]
    for variant in VARIANTS:
        if variant in VISUAL:continue
        try:
            info=freeze_cal(p,'L',x,[variant])
            r.update(info['templates'])
            print(variant,'ok',[(v,t['p'],t['v'],t['prompt_end'])for v,t in r[variant].items()])
        except Exception:
            traceback.print_exc();print('error',variant);err.append(variant)
    assert not err,err
    info['templates']=r
    with open('runtime/render_L_a.json','x') as f:json.dump(info,f)
