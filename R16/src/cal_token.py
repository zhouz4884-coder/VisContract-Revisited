import sys,json,os,torch,transformers as tr
from pathlib import Path
from render16 import render,route
tag=sys.argv[1];proc=tr.AutoProcessor.from_pretrained(os.environ['M_'+tag],local_files_only=True,trust_remote_code=False)
print(tr.__version__,type(proc))
items=[json.loads(l)for l in Path("input/cal_inputs.jsonl").read_text().splitlines()]
for variant in sys.argv[2:]:
 for v in ('number','letter'):
    try:
        z=[r for r in items if r['parent']=='cal_0000'and r['vocab']==v]
        o=render(proc,tag,route(z),variant,'cpu')
        print(variant,v,[(k,str(t.shape) if hasattr(t,'shape')else (str(t)[:100] if k!='extra' else list(t))) for k,t in o.items()if k in ('prefix','question','p','v','code','box','ids','cand','extra')])
    except Exception as e:
        import traceback;traceback.print_exc()
