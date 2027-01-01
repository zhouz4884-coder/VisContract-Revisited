"""Rebuild one R16 model panel in a *new* private directory with a local snapshot.
Run the non-GPU checks with --prepare-only. Never edit a sealed experiment.
"""
import os,sys,json,hashlib,argparse,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2),encoding='utf8')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',choices=list('QEL'))
    ap.add_argument('fresh',type=Path)
    ap.add_argument('--model',type=Path)
    ap.add_argument('--prepare-only',action='store_true')
    a=ap.parse_args()
    assert __debug__
    os.umask(0o077)
    t=a.tag
    lock=read(ROOT/'formal'/('lock_L.json' if t=='L'else 'lock.json'))
    spec=lock['models'][t]
    os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
      HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
      CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    if not a.prepare_only:
        assert a.model is not None
        a.model=a.model.resolve(strict=True)
        for pin in lock[t]:
            digest,name=pin.split('  ',1)
            assert sha(a.model/name)==digest,name
        os.environ['M_'+t]=str(a.model)
    path=a.fresh.resolve()
    assert not path.is_relative_to(ROOT), 'use a fresh directory outside the frozen release'
    path.mkdir(parents=True,exist_ok=False)
    d=path/'r16'/'private'/'model'/'run'
    d.mkdir(parents=True)
    for name in ['src','protocol']:shutil.copytree(ROOT/name,d/name)
    for name in ['runtime','formal','logs','out','private']:(d/name).mkdir()
    for name,h in lock['files'].items():
        if name!='protocol/R16_Goal.zh.md':assert sha(d/name)==h,name
    sys.path[:0]=[str(d/'src'),str(d/'protocol')]
    os.chdir(d)
    from r16_blocks import build
    assert build(d/'input')==lock['inputs']
    print('prepared',d,flush=True)
    if a.prepare_only:return
    if t=='L':
        (path/'models').mkdir()
        (path/'models'/'Llama-3.1-8B-Instruct').symlink_to(a.model,target_is_directory=True)
        from loader_L import load
    else:from loader import load
    from panels16 import dispatch
    from render16 import freeze_cal,VISUAL,VARIANTS
    from recheck import repeat
    import torch
    m=load(t)
    for k in ['source','tr','slots','torch','eos']:
        assert m.info[k]==spec['env'][k],k
    inputs=list(map(json.loads,Path('input/cal_inputs.jsonl').open()))
    accepted=freeze_cal(m.proc,t,inputs,variants=[k for k in VARIANTS if not (t=='L'and k in VISUAL)])
    for v in accepted['templates']:
        for u in accepted['templates'][v]:
            assert accepted['templates'][v][u]['cand']==spec['templates']['templates'][v][u]['cand']
    def execute(script,job):
        p=Path('src')/(script+'.py')
        exec(compile(p.read_bytes(),str(p),'exec'),dict(model=m,job=job,__name__='__main__'))
    with torch.no_grad():
        execute('pilot_calibration',dict(limit=24,ver='a'))
        assert read(Path('runtime/cal_'+t+'_a.json'))['sel']==spec['layer']
        execute('pilot',dict(ver='precheck',cases=[['text','deep'],['bridge','bridge']]))
        main=[x[:2] for x in lock['steps'] if x[2]=='core']
        cal=[['cal',v,f]for s,v in main if s=='xfer'for f in ['predict','core']]
        dispatch(m,dict(ver='cal2',tasks=cal))
        write(Path('formal/lock.json'),lock)
        run=dict(ver='formal',tasks=lock['steps'])
        dispatch(m,run)
        for split,variant in main:repeat(m,run,split,variant)
        if read(ROOT/'formal/gate.json')['any_output_change']:
            dispatch(m,dict(ver='formal',tasks=lock['steps_conditional']))
    import offline
    for split,variant in main:
        offline.stage(Path('out/formal_'+t),split,variant,Path('out/cal2_'+t),None,'local_analysis')
    print('Unpublished replay only. Keep all per-input files private.')
if __name__=='__main__':main()
