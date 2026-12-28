"""Diagnose backward reproducibility with fixed BF16 forward states and controls."""
import sys,json,time,torch,io,zipfile
from pathlib import Path
import center as c
from torch.nn.attention import SDPBackend,sdpa_kernel
from contextlib import nullcontext
def stats(net,proc,path,qf,ix):
    q=c.t.questions(qf)[ix]
    with zipfile.ZipFile(path) as f:
        im=c.b.Image.open(io.BytesIO(f.read(q['id']+'.jpg'))).convert('RGB')
    with torch.no_grad():
        cache,s,e,pos=c.prefix(net,proc,im);m=(e-s+15)//16
        a,b,_=c.a.feats(cache,s,e,torch.float32)
        order=c.a.block(a,b,[m]).sort().values
        z=c.cube.compressed(cache,s,e,order)
        ts=c.t.suffix(proc.tokenizer,q['qs'][0]['q'],'doc')
        hist=c.cube.teacher(net,cache,ts,pos,4,net.generation_config.eos_token_id)
        teacher=c.calculate(net,ts,pos,cache,s,e,z,m,hist,None).log_softmax(-1)
    report={}
    for mode in ('orig','math'):
        with (sdpa_kernel(SDPBackend.MATH) if mode=='math' else nullcontext()):
            v=[c.trial(net,ts,pos,cache,s,e,z,m,hist,teacher,3/7,f) for f in (False,False,True,True)]
            diff=(torch.tensor([w['grad'] for w in v])-torch.tensor(v[0]['grad'])).abs().amax(-1)
            report[mode]=dict(topmatch=all(w['top']==v[0]['top'] for w in v),lossmatch=all(w['loss']==v[0]['loss'] for w in v),
                              max_diff=diff.tolist(),obs=v,peak=torch.cuda.max_memory_allocated())
            print(ix,mode,report[mode]['topmatch'],report[mode]['lossmatch'],diff.tolist(),v[0]['grad'],flush=True)
    return report
if __name__=='__main__':
    net,proc=c.getmodel('25');net.requires_grad_(False)
    r=[stats(net,proc,*z) for z in [('info_dev48.zip','info48.json',0),('../vo32.zip','../two32.json',0)]]
    with open('grad_diag.json','x') as f:json.dump(r,f)
    print('completed 2')
