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
            # Isometry plus a change of units. All coordinates and distances are translated by exactly the same target.
            unit=out['ES'][idx].sqrt();center=vec[4]
            norm=[(u-(center[:,None] if k==0 else center))/unit for k,u in enumerate(vec)]
            for backend in ['torch','auto']:
                ops=[u.cpu() for u in norm] if backend=='torch' else norm
                ans=old(*ops,rtol=1e-7,steps=4096,backend=backend)
                projected=entry(ans)
                for k in ['ES','lower','upper']:projected[k]*=unit.item()**2
                assert projected['lower']<=result['cuda']['upper'] and projected['upper']>=result['cuda']['lower']
                result['translated_'+backend]=projected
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

if __name__=='__main__':run(*sys.argv[1:])
