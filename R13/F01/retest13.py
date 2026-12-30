"""Isolated ungraded CAL replay of a numerical exception; CPU SVD vs CUDA."""
from base13b import *
import opt13final as opt
import fixed13h as fixed
import hookmain as hook
@torch.no_grad()
def run(tag,label):
    assert tag=='Q'
    m,meta=env(tag);d=open_page(m,8,True)
    y,caps=capture(d)[0]
    old=opt.q_project
    info=[]
    def audit(*args,**kw):
        out=old(*args,**kw)
        for idx in ((~out['degenerate'])&(~out['converged'])).nonzero().flatten().tolist():
            vec=[u[idx:idx+1].clone() for u in args]
            def entry(t,j=0):
                return {k:t[k][j].item() for k in ['ES','lower','upper','converged','steps','degenerate']}
            reference=old(*[u.cpu() for u in vec],rtol=1.e-7,steps=4096,backend='torch')
            refined=old(*vec,rtol=1.e-3,steps=4096)
            result=dict(head=idx,cuda=entry(out,idx),cpu=entry(reference),refined=entry(refined))
            lo=max(t['lower'] for t in (result['cuda'],result['cpu'],result['refined']))
            hi=min(t['upper'] for t in (result['cuda'],result['cpu'],result['refined']))
            result['overlap']=lo<=hi+1.e-12
            assert result['overlap']
            info.append(result)
        return out
    opt.q_project=audit
    sub=fixed.view(d,1,{1:caps[1]},check=False)
    opt.q_project=old
    print('RECHECK',info,sub[0]['Q'])
    write(Z/label/'exception.json',dict(audit=info,summary=sub[0]['Q'],env=meta))
    # Same-state dry run includes every step of this single CAL prompt, no generation.
    for arm in ['LLL','HHH','21','LLH','HHL','LLI','HHI','S','R','Q']:
        t=r.clock()
        z,a=hook.simple(d,arm)
        if arm in ('LLL','HHH','21'):
            native=older.raw_single(d.p,d.packs[hook.carrier(arm)],d.histories[0],False)[0]
            assert torch.equal(z,native),arm
        print('CAL',arm,r.clock()-t,a.get('Qbounds'),a.get('tie_cast'))
        write(Z/label/(arm+'.json'),dict(sec=r.clock()-t,check=a))
if __name__=='__main__':run(*sys.argv[1:])
