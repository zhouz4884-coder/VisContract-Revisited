"""Identical main condition. A two-row BF16/u33 batch limits backward activation memory for one optional VJP timing."""
from pathlib import Path
import torch,q9_run as run
from q9_core import clock,INDEX,ARMS,digest
_original=run.env
def fixed_env(*args):
    return dict(**_original(*args),safe_driver=digest(__file__),vjp_batch=2)
def probe(m,p,ids,out,z):
    ref=out['answers']['full'];h=ref['ids'][:4]
    if len(h)<4 and ref['eos']:h.append(m.ends[0])
    t=clock()
    with torch.no_grad():
        control=run.Attention(p);v,_=control.run(m,ids,run.tr.DynamicCache())
        assert torch.equal(v[:,0],z)
        repeat_sec=clock()-t
        t=clock();tok=torch.cat([ids,ids.new_tensor([h[:-1]])],1)
        y,_=control.run(m,tok,None,0,len(h));teacher=clock()-t
        del v,y,control
    old=run.ARMS
    try:
        run.ARMS=[ARMS[INDEX[k]]for k in ('full','u33')]
        with torch.no_grad():
            base,_=run.Attention(p).run(m,ids)
        with torch.enable_grad():
            ctl=run.Attention(p,None,True);t=clock()
            y,_=ctl.run(m,ids)
            fwd=clock()-t;assert torch.equal(y,base)
            t=clock()
            grad,=torch.autograd.grad(y[1,0,base[0,0].argmax()],ctl.leaf)
            vt=clock()-t
            assert torch.isfinite(grad).all()and grad.abs().max()>0
            return dict(repeat=repeat_sec,teacher=teacher,T=len(h),vjp_forward=fwd,vjp=vt,
                vjp_abs=float(grad.abs().max()),vjp_same=True,vjp_batch=2,
                shape_kl=float(torch.nn.functional.kl_div(base[1,0].double().log_softmax(-1),
                  z[INDEX['u33']].double().softmax(-1),reduction='sum')))
    finally:run.ARMS=old
if __name__=='__main__':
    run.probes=probe;run.env=fixed_env;run.main()

