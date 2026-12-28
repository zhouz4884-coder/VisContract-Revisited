"""Matched single-layer interventions, plus the two mid-pairs. Loss = KL versus same-batch BF16 over <=4 common steps."""
from pathlib import Path
import torch,sys,json,os,time
import phase,robust,scan,adapters3 as ad
from adapters3 import write,sha
def plan(full):
    layers=sorted({i+d for i in full for d in (-4,-2,-1,0,1,2,4)})
    return [('bf',0),('base',0)]+[(str(i),1<<i) for i in layers]+[('17_23',(1<<17)|(1<<23)),('19_21',(1<<19)|(1<<21)),('dup',0)]
@torch.inference_mode()
def main():
    job,model=sys.argv[1:3];dest=Path(job);dest.mkdir(exist_ok=False)
    if 'PHASE_MEM' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['PHASE_MEM']),0)
    net,proc=ad.load(model);phases=phase.inspect(net);tests=plan(phases['center'])
    assert net.L==34 and model=='gemma'
    ad.sets['phase']=('doc_phase96.zip','doc_phase96.json','doc')
    modes=['base','bf16','uncorrected']
    write(dest/'env.json',dict(**ad.identity(net),argv=sys.argv,script=sha(__file__),phase=sha(phase.__file__),scanner=sha(scan.__file__),
         robust=sha(robust.__file__),phases=phases,modes=modes,plan=tests,archive=sha('doc_phase96.zip')))
    net.group,net.G=1,net.L
    start=time.time();i=0
    for r in ad.iterate('phase',0,96):
        u=scan.pre(net,proc,r,4,i==0)
        seq=len(u['ctl']['teacher'])
        rec=dict(src=r['src'],qid=r['qid'],T=seq,cost={},N=u['n'])
        ref=None
        for mode in modes:
            view=robust.make(u,mode)
            ctrl=robust.Ctrl(net,view,tests,mode)
            z=ad.forward(net,u['pos'],u['inputs'],ctrl,len(tests),seq)
            if i==0 and mode=='base':assert torch.equal(z,ad.forward(net,u['pos'],u['inputs'],scan.Ctrl(net,u,tests),len(tests),seq))
            assert torch.equal(z[1],z[-1])
            if ref is None:ref=z[:2].clone()
            if mode=='bf16':assert torch.equal(z[0],z[1]) and torch.equal(ref[0],z[0])
            else:assert torch.equal(z[:2],ref)
            lr=z.float().log_softmax(-1)
            kl=(lr[0].exp()*(lr[0]-lr)).sum(-1)
            high=(lr[1].exp()*(lr[1]-lr)).sum(-1)
            assert torch.isfinite(kl).all() and torch.isfinite(high).all()
            rec['cost'][mode]={name:dict(kl=v,high=h)for (name,_),v,h in zip(tests,kl.tolist(),high.tolist())}
            del ctrl,view,z,kl,lr,high
        write(dest/f'i{i:04d}.json',rec);i+=1;del u
        print(i,round(time.time()-start,1),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert i==96;print('completed',i)
if __name__=='__main__':main()