import json,torch,traceback
from pathlib import Path
import render16 as rr
tag=model.tag
for variant in job['variants']:
 for vocab in ('number','letter'):
    try:
        z=[r for r in map(json.loads,Path('input/cal_inputs.jsonl').read_text().splitlines()) if r['parent']=='cal_0000'and r['vocab']==vocab]
        items=rr.route(z)
        o=rr.render(model.proc,tag,items,variant)
        print(variant,vocab,tuple(o['prefix'].shape),tuple(o['question'].shape),o['p'],o['v'],o['code'],list(o['extra']),flush=True)
        out=model.net.model(input_ids=o['prefix'],use_cache=True,return_dict=True,**o['extra'])
        cache=out.past_key_values
        print('model-ok',len(cache.layers),cache.layers[0].keys.shape,cache.layers[-1].keys.shape,getattr(out,'rope_deltas',None),flush=True)
        del cache,out
    except Exception:traceback.print_exc()
