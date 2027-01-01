from freeze16 import *
def extension():
    spec=rd('formal/lock.json')
    for f,h in spec['files'].items():assert sha(f)==h
    assert spec['external']['renderer_sha']==sha('runtime/render_L_a.json')
    for j in [0,1,2]:
        assert rd(f'runtime/queue_L_a/{j}.done')['status']=='ok'
    refs={f:sha(f)for f in ['runtime/cal_L_a.json','runtime/render_L_a.json','runtime/llama.weights']}
    weights=Path('runtime/llama.weights').read_text().splitlines()
    assert len([x for x in weights if x.endswith('.safetensors')])==4
    for v in ['text','reword']:
        for f in ['core.complete','before.json','predictions.lock.jsonl','observations.jsonl']:
            name=f'out/cal2_L/cal_{v}/'+f;refs[name]=sha(name)
    cal=rd('runtime/cal_L_a.json')
    assert cal['sel']==cal['scores'].index(max(cal['scores']))
    spec['models']={'L':dict(name=spec['external']['name'],layer=cal['sel'],scores=cal['scores'],env=rd('runtime/queue_L_a/env.json'),
         refs=refs,templates=rd('runtime/render_L_a.json'))}
    spec['L']=weights
    spec['steps']=[s for s in spec['steps']if s[1]not in ('image','image_askp','blank','blank_askp','full')]
    spec['parent_lock']=sha('formal/lock.json')
    spec['created']=time.time()
    write('formal/lock_L.json',spec)
    print(sha('formal/lock_L.json'))
if __name__=='__main__':extension()
