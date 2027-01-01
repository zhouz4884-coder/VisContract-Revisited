import render16 as rr
import json,torch,traceback
from pathlib import Path
cal=[json.loads(s) for s in Path('input/cal_inputs.jsonl').read_text().splitlines()]
infos={}
for k in rr.VARIANTS:
    try:
        info=rr.freeze_cal(model.proc,model.tag,cal,[k])
        infos[k]=info['templates'][k]
        print(k,'ok')
    except Exception:traceback.print_exc();print(k,'error')
assert len(infos)==len(rr.VARIANTS)
info['templates']=infos
with Path('runtime/render_'+model.tag+'_'+job['ver']+'.json').open('x')as f:json.dump(info,f)
